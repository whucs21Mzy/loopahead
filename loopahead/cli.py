"""Serve LoopAhead or its native AR control through SGLang."""

import argparse
from types import SimpleNamespace

from .config import load_profile


def run_detokenizer(server_args, port_args):
    from transformers import PreTrainedConfig
    from sglang.srt.managers.detokenizer_manager import DetokenizerManager, run_detokenizer_process
    from .integrations.sglang import use_ouro_tokenizer_special_tokens

    class RecurrentDetokenizer(DetokenizerManager):
        def init_tokenizer(self, args):
            super().init_tokenizer(args)
            config, _ = PreTrainedConfig.get_config_dict(
                args.model_path, cache_dir=args.download_dir, revision=args.revision)
            use_ouro_tokenizer_special_tokens(SimpleNamespace(model_type=config.get('model_type')), self.tokenizer)

    return run_detokenizer_process(server_args, port_args, detokenizer_manager_class=RecurrentDetokenizer)


def parser():
    from sglang.srt.server_args import ServerArgs

    result = argparse.ArgumentParser(description=__doc__)
    ServerArgs.add_cli_args(result)
    result.set_defaults(attention_backend='triton', dtype='bfloat16', host='127.0.0.1',
                        port=30000, max_running_requests=1, trust_remote_code=True,
                        context_length=2048, mem_fraction_static=None, random_seed=1234,
                        triton_attention_num_kv_splits=1)
    result.add_argument('--profile', required=True, help='built-in profile name or JSON path')
    result.add_argument('--method', choices=['loopahead', 'ar'], default='loopahead')
    result.add_argument('--step-size', type=int)
    result.add_argument('--second-depth', type=int)
    result.add_argument('--tree-nodes', type=int)
    result.add_argument('--tree-depth', type=int)
    result.add_argument('--reserve', type=int)
    result.add_argument('--breadth', type=int)
    return result


def main(argv=None):
    args_parser = parser()
    args = args_parser.parse_args(argv)
    try:
        profile = load_profile(args.profile).override(
            **{key: getattr(args, key) for key in
               ['step_size', 'second_depth', 'tree_nodes', 'tree_depth', 'reserve', 'breadth']})
    except (ValueError, TypeError) as exc:
        args_parser.error(str(exc))
    profile.apply_environment()
    if args.mem_fraction_static is None:
        args.mem_fraction_static = profile.mem_fraction_static
    if not 0 < args.mem_fraction_static < 1:
        args_parser.error('mem_fraction_static must be between zero and one')

    from transformers import PreTrainedConfig
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.entrypoints.http_server import launch_server
    from .integrations.sglang import init_recurrent_tokenizer_manager, install_sglang_config_compatibility
    from .modeling.contracts import recurrence_count

    config, _ = PreTrainedConfig.get_config_dict(args.model_path, cache_dir=args.download_dir,
                                              revision=args.revision)
    if config.get('model_type') not in {'ouro', 'huginn_raven'}:
        args_parser.error('the checkpoint must be a supported looped or recurrent transformer')
    if config['model_type'] == 'huginn_raven':
        args.enable_deterministic_inference = True
    if recurrence_count(SimpleNamespace(**config)) != profile.recurrence:
        args_parser.error('the profile must preserve the checkpoint full recurrence count')
    if args.method == 'loopahead' and config['model_type'] == 'ouro' and profile.step_size != 1:
        args_parser.error('Ouro tree verification requires --step-size=1')
    if config['model_type'] == 'huginn_raven' and args.skip_tokenizer_init:
        args_parser.error('recurrent checkpoints require tokenizer initialization')
    if args.pp_size != 1 or args.tp_size != 1:
        args_parser.error('this runtime uses one GPU per replica')
    if args.max_running_requests != 1:
        args_parser.error('this runtime serves one external request at a time')
    if args.model_impl not in ('auto', 'sglang'):
        args_parser.error('use the SGLang model implementation')

    if args.method == 'loopahead':
        from .server.scheduler import run_loopahead_scheduler_process as scheduler
        architecture = 'RecurrentServingModel'
        args.disable_overlap_schedule = True
        args.page_size = 1
    else:
        from .server.baseline_scheduler import run_recurrent_scheduler_process as scheduler
        architecture = 'LoopedRecurrentServingModel'
        if config['model_type'] == 'huginn_raven':
            args.disable_radix_cache = True
            args.chunked_prefill_size = -1
    args.model_config_parser = install_sglang_config_compatibility(architecture)
    server_args = ServerArgs.from_cli_args(args)
    server_args.recurrent_step_size = profile.step_size
    server_args.recurrent_second_step = (
        profile.second_depth // profile.step_size if profile.second_depth is not None else None)
    server_args.draft_ngram = profile.ngram
    server_args.draft_max_breadth = profile.max_breadth
    server_args.draft_q1_tree_nodes = profile.tree_nodes
    server_args.draft_q1_tree_depth = profile.tree_depth
    server_args.draft_q1_tree_warmup_tokens = profile.warmup_tokens
    server_args.draft_q1_tree_min_mean_accepted = profile.yield_threshold
    launch_server(server_args, init_tokenizer_manager_func=init_recurrent_tokenizer_manager,
                  run_scheduler_process_func=scheduler, run_detokenizer_process_func=run_detokenizer)

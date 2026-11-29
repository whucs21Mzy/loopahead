"""Checkpoint-owned Ouro chat protocol, including released Thinking variants.

This module never initializes CUDA, changes model equations or edits downloaded
checkpoints. Thinking is detected from template metadata, not a directory name;
copied checkpoints must not silently become non-thinking models.
"""
import json
from pathlib import Path


def ouro_metadata(model):
    path = Path(model).resolve()
    config = json.loads((path / 'config.json').read_text())
    tokenizer_config = json.loads((path / 'tokenizer_config.json').read_text())
    if config.get('model_type') != 'ouro':
        raise ValueError('Ouro chat protocol requires an Ouro checkpoint')
    template = tokenizer_config.get('chat_template')
    if not isinstance(template, str) or not template:
        raise ValueError('Ouro checkpoint must own a chat template')
    thinking = 'enable_thinking' in template and '<think>' in template
    if path.name.endswith('-Thinking') and not thinking:
        raise ValueError('Thinking checkpoint lacks its thinking chat template')
    loops = config.get('total_ut_steps')
    if isinstance(loops, bool) or not isinstance(loops, int) or loops < 1:
        raise ValueError('Ouro total_ut_steps must be a positive integer')
    if config.get('early_exit_step') is not None or config.get('early_exit_threshold', 1.) != 1.:
        raise ValueError('fixed-depth Ouro serving requires full-loop exit; adaptive exit is not supported')
    return config, thinking


def ouro_stop_ids(model, tokenizer, config=None):
    """Use target EOS and chat-turn boundaries, never </think> as a stop."""
    path = Path(model)
    if config is None:
        config, _ = ouro_metadata(path)
    generation_file = path / 'generation_config.json'
    generation = json.loads(generation_file.read_text()) if generation_file.is_file() else {}
    eos = generation.get('eos_token_id', config.get('eos_token_id'))
    eos = [eos] if isinstance(eos, int) and not isinstance(eos, bool) else eos
    if not isinstance(eos, list) or not eos:
        raise ValueError('Ouro generation EOS IDs must be nonempty')
    vocab = config['vocab_size']
    if any(isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < vocab for token in eos):
        raise ValueError('Ouro stop ID is outside the target vocabulary')
    turn = tokenizer.convert_tokens_to_ids('<|im_end|>')
    stops = sorted(set(eos + ([turn] if turn is not None and turn != tokenizer.unk_token_id else [])))
    if any(isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < vocab for token in stops):
        raise ValueError('Ouro stop ID is outside the target vocabulary')
    return list(eos), stops


def render_ouro_chat(model, tokenizer, messages, *, enable_thinking=None):
    """Preserve literal template characters and encode exactly once, no BOS."""
    config, thinking = ouro_metadata(model)
    enabled = thinking if enable_thinking is None else enable_thinking
    if not isinstance(enabled, bool) or enabled and not thinking:
        raise ValueError('thinking mode requires a checkpoint-owned thinking template')
    rendered = tokenizer.apply_chat_template(messages, tokenize=False,
        add_generation_prompt=True, enable_thinking=enabled)
    if enabled and not rendered.rstrip().endswith('<think>'):
        raise ValueError('Thinking checkpoint did not render its generation prefix')
    eos, stops = ouro_stop_ids(model, tokenizer, config)
    return dict(text=rendered, input_ids=tokenizer.encode(rendered, add_special_tokens=False),
        eos_token_ids=stops, model_eos_ids=eos, enable_thinking=enabled,
        template_variant='official_exact_thinking' if enabled else 'official_exact',
        official_literal_backslash_n_count=rendered.count('\\n'),
        official_actual_newline_count=rendered.count('\n'))


def thinking_output(text, *, entered_thinking):
    """Expose reasoning and answer without changing raw text or token metrics.

    The opening <think> is normally in the INPUT, not in generated text. A
    truncated thought is not an empty successful answer. Content after EOS is
    checked separately from the textual reasoning/answer boundary.
    """
    if not entered_thinking:
        return dict(reasoning=None, answer=text, reasoning_closed=None)
    thought, marker, answer = text.partition('</think>')
    if thought.startswith('<think>'):
        thought = thought[len('<think>'):]
    return dict(reasoning=thought.strip(), answer=answer.strip() if marker else None,
        reasoning_closed=bool(marker))


def decode_ouro_output(tokenizer, output_ids, *, entered_thinking):
    """Keep the special-token boundary hidden by skip_special_tokens=True.

    Decode AFTER measurement; no tokenization or CPU synchronization is added
    to the decode hot path. Never infer an answer boundary from prose such as
    'Final answer:' appearing inside an unfinished thought.
    """
    ids = list(output_ids)
    result = dict(raw_text=tokenizer.decode(ids, skip_special_tokens=False),
                  text=tokenizer.decode(ids, skip_special_tokens=True))
    if not entered_thinking:
        parts = dict(reasoning=None, answer=result['text'], reasoning_closed=None)
    else:
        closer = tokenizer.encode('</think>', add_special_tokens=False)
        position = next((i for i in range(len(ids) - len(closer) + 1)
            if closer and ids[i:i + len(closer)] == closer), None)
        parts = dict(reasoning=tokenizer.decode(ids[:position] if position is not None else ids,
                skip_special_tokens=True).strip(),
            answer=(tokenizer.decode(ids[position + len(closer):], skip_special_tokens=True).strip()
                    if position is not None else None),
            reasoning_closed=position is not None)
    result['thinking'] = parts
    return result

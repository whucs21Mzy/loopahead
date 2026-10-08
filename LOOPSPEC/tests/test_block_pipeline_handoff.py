"""CPU-only checks for exact process identity and preserved child exit codes."""
from pathlib import Path
import os
import signal
import subprocess
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from resume_block_pipeline_ablation import parse_proc_stat, process, verify_dispatcher


def test_process_stat_with_spaces_and_right_parenthesis_in_name():
    fields = ['0'] * 50
    fields[0], fields[1], fields[19], fields[49] = 'Z', '123', '456', str(7 << 8)
    parsed = parse_proc_stat('111 (odd name) here) ' + ' '.join(fields))
    assert parsed == dict(state='Z', ppid=123, start_ticks=456, wait_status=7 << 8)
    assert os.waitstatus_to_exitcode(parsed['wait_status']) == 7


def test_own_cpu_process_identity_is_read_only():
    info = process(os.getpid())
    assert info['pid'] == os.getpid() and info['ppid'] == os.getppid()
    assert info['state'] != 'Z' and info['start_ticks'] > 0


@pytest.mark.parametrize('bad', ['missing-worker', 'wrong-root', 'wrong-script', 'zombie'])
def test_refuses_to_signal_unrelated_or_reused_dispatcher_identity(bad):
    root=Path('/tmp/example-benchmark')
    argv=['python',str(root/'runtime/scripts/benchmark_block_pipeline_ablation.py'),
          '--root',str(root),'--worker']
    state='S'
    if bad == 'missing-worker': argv.remove('--worker')
    if bad == 'wrong-root': argv[3]='/tmp/other-benchmark'
    if bad == 'wrong-script': argv[1]='/tmp/some-other-script.py'
    if bad == 'zombie': state='Z'
    with pytest.raises(ValueError, match='except this queue'):
        verify_dispatcher(dict(state=state, argv=argv),root)


def test_kernel_exit_status_can_be_recovered_before_parent_reaps():
    # Only a subprocess created here; no scheduler/model/GPU processes touched.
    child=subprocess.Popen([sys.executable,'-c','raise SystemExit(7)'])
    try:
        deadline=time.monotonic()+5
        while time.monotonic() < deadline:
            info=process(child.pid)
            if info['state'] == 'Z':
                assert os.waitstatus_to_exitcode(info['wait_status']) == 7
                break
            time.sleep(.02)
        else:
            pytest.fail('Our owned child did not finish before timeout')
    finally:
        child.wait(timeout=5)


def test_pausing_our_cpu_dispatcher_does_not_pause_its_child(tmp_path):
    # Popen return code is reaped only on CONT, exactly as in the live handoff.
    code=('import subprocess,sys,time; '
          'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(.25); raise SystemExit(7)"]); '
          'print(p.pid,flush=True); p.wait(); time.sleep(.1)')
    parent=subprocess.Popen([sys.executable,'-u','-c',code],stdout=subprocess.PIPE,text=True)
    child_pid=int(parent.stdout.readline())
    try:
        os.kill(parent.pid,signal.SIGSTOP)
        deadline=time.monotonic()+5
        while time.monotonic() < deadline:
            if process(parent.pid)['state'] == 'T' and process(child_pid)['state'] == 'Z':
                assert os.waitstatus_to_exitcode(process(child_pid)['wait_status']) == 7
                break
            time.sleep(.02)
        else:
            pytest.fail('Owned CPU child did not finish independently of stopped parent')
    finally:
        os.kill(parent.pid,signal.SIGCONT)
        parent.wait(timeout=5)

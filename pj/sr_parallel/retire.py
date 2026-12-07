"""Retire only a verified parent experiment after its successor is running."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import pwd
import signal
import socket
import subprocess
import time


def identity(pid):
    process = Path('/proc') / str(pid)
    return dict(pid=pid, uid=process.stat().st_uid,
        start_ticks=(process / 'stat').read_text().rsplit(')', 1)[1].split()[19],
        argv=(process / 'cmdline').read_bytes().decode().strip('\0').split('\0'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    os.umask(0o007)
    plan = json.loads((args.experiment / 'plan.json').read_text())
    spec = plan['tasks'][args.variant]
    parent = spec['parent_processes']
    assert pwd.getpwuid(os.getuid()).pw_name == 'xiangfeng'
    assert socket.gethostname().split('.')[0].replace('-', '_') == parent['node'].replace('-', '_')
    proof = args.experiment / 'probes' / (args.variant + '_parent_processes.json')
    if args.capture:
        worker, trainer = identity(parent['worker']), identity(parent['trainer'])
        assert worker['uid'] == trainer['uid'] == os.getuid()
        assert args.variant in worker['argv']
        assert '--run-dir' in trainer['argv'] and spec['parent_run'] in trainer['argv']
        assert 'families.train' in trainer['argv'] or 'sr.train' in trainer['argv']
        assert int((Path('/proc') / str(parent['trainer']) / 'stat').read_text().rsplit(')', 1)[1].split()[1]) == parent['worker']
        children = subprocess.check_output(['ps', '--ppid', str(parent['trainer']), '-o', 'pid='], text=True)
        records = [worker, trainer] + [identity(int(pid)) for pid in children.split()]
        assert all(item['uid'] == os.getuid() for item in records)
        assert all('--run-dir' in item['argv'] and spec['parent_run'] in item['argv'] for item in records[2:])
        proof.write_text(json.dumps(dict(status='captured', processes=records), indent=2) + '\n')
        print('PARENT_IDENTITIES_CAPTURED', args.variant, [r['pid'] for r in records], flush=True)
        return
    records = json.loads(proof.read_text())['processes']
    for item in records:
        assert identity(item['pid']) == item, 'PID identity changed; refusing signals'
        assert not any('vllm' in argument.lower() or Path(argument).name == 'gg' for argument in item['argv'])
    run = args.experiment / 'runs' / args.variant
    assert json.loads((run / 'resume_validation.json').read_text())['status'] == 'passed'
    progress = json.loads((run / 'distributed_status.json').read_text())
    migration = json.loads((run / 'migration.json').read_text())
    assert progress['status'] == 'training' and progress['step'] >= migration['parent_step'] + 100
    # The native parent worker and its exact trainer/DataLoader children are the
    # only signal targets. Allocation holders and VLLM PIDs cannot enter this list.
    for item in records:
        try:
            os.kill(item['pid'], signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        alive = []
        for item in records:
            try:
                if identity(item['pid']) == item:
                    alive.append(item['pid'])
            except FileNotFoundError:
                pass
        if not alive:
            break
        time.sleep(.5)
    assert not alive, f'Parent PIDs still alive: {alive}; no forced kill attempted'
    raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,process_name',
        '--format=csv,noheader,nounits'], text=True)
    result = dict(status='migrated', successor_experiment=str(args.experiment), successor_run=str(run),
        resumed_step=migration['parent_step'], successor_observed_step=progress['step'],
        signaled_verified_parent_pids=[item['pid'] for item in records],
        gpu_processes_after=list(csv.reader(io.StringIO(raw))))
    target = args.experiment / 'status' / (args.variant + '_parent_retired.json')
    target.write_text(json.dumps(result, indent=2) + '\n')
    old_status = Path(spec['parent_experiment']) / 'status' / (args.variant + '.json')
    if old_status.exists():
        (args.experiment / 'status' / (args.variant + '_parent_status.json')).write_bytes(old_status.read_bytes())
        temporary = old_status.with_suffix('.json.migrated.tmp')
        temporary.write_text(json.dumps(result, indent=2) + '\n')
        temporary.replace(old_status)
    print('PARENT_RETIRED', args.variant, result['signaled_verified_parent_pids'], flush=True)


if __name__ == '__main__':
    main()

"""Keep a localhost SSH dashboard tunnel alive independently of the chat process.

Stop by creating STATE_DIR/STOP. Remove it before starting again.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import traceback
import time
import urllib.request


def atomic_status(path, record):
    """Windows readers can briefly prevent replacement; do not drop SSH for telemetry."""
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(record,indent=2),'utf8')
    for attempt in range(6):
        try:temp.replace(path);return
        except PermissionError:
            if attempt==5:raise
            time.sleep(.05*(attempt+1))


class ChildJob:
    """On Windows, hard-killing the guardian must also release its SSH listener."""
    def __init__(self):
        self.handle=None
        if os.name!='nt':return
        import ctypes
        from ctypes import wintypes as w
        class Basic(ctypes.Structure):
            _fields_=[('process_time',ctypes.c_longlong),('job_time',ctypes.c_longlong),
                ('flags',w.DWORD),('min_working',ctypes.c_size_t),('max_working',ctypes.c_size_t),
                ('active',w.DWORD),('affinity',ctypes.c_size_t),('priority',w.DWORD),('scheduling',w.DWORD)]
        class IO(ctypes.Structure):
            _fields_=[(name,ctypes.c_ulonglong) for name in ('reads','writes','other','read_bytes','write_bytes','other_bytes')]
        class Extended(ctypes.Structure):
            _fields_=[('basic',Basic),('io',IO),('process_memory',ctypes.c_size_t),
                ('job_memory',ctypes.c_size_t),('peak_process',ctypes.c_size_t),('peak_job',ctypes.c_size_t)]
        self.kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes=[ctypes.c_void_p,w.LPCWSTR]
        self.kernel.CreateJobObjectW.restype=w.HANDLE
        self.kernel.SetInformationJobObject.argtypes=[w.HANDLE,ctypes.c_int,ctypes.c_void_p,w.DWORD]
        self.kernel.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE]
        self.kernel.CloseHandle.argtypes=[w.HANDLE]
        self.handle=self.kernel.CreateJobObjectW(None,None)
        if not self.handle:raise ctypes.WinError(ctypes.get_last_error())
        limits=Extended();limits.basic.flags=0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.kernel.SetInformationJobObject(self.handle,9,ctypes.byref(limits),ctypes.sizeof(limits)):
            self.close();raise ctypes.WinError(ctypes.get_last_error())

    def assign(self, process):
        if self.handle and not self.kernel.AssignProcessToJobObject(self.handle,int(process._handle)):
            import ctypes
            process.terminate();process.wait()
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self.handle:self.kernel.CloseHandle(self.handle);self.handle=None


def http_health(port):
    # Reading the run catalogue can wait behind a large history request. That
    # application work is not evidence of a broken SSH transport.
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/',timeout=5) as response:
        body=response.read(128*1024).decode('utf8')
        if response.status!=200 or '<title>训练观测台</title>' not in body:
            raise ValueError('Forwarded service did not return the dashboard page')


def should_rebuild(failures,session_age,unhealthy_age):
    """Allow SSH startup and brief application/network stalls to settle."""
    return failures>=6 and session_age>=45 and unhealthy_age>=90


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',required=True)
    p.add_argument('--ssh-port',type=int,default=22)
    p.add_argument('--port',type=int,default=18767)
    p.add_argument('--state-dir',type=Path,required=True)
    args=p.parse_args()
    folder=args.state_dir.resolve();folder.mkdir(parents=True,exist_ok=True)
    lock=socket.socket()
    if os.name=='nt':lock.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
    lock.bind(('127.0.0.1',args.port+1));lock.listen(1)
    ssh=shutil.which('ssh')
    if not ssh:raise RuntimeError('OpenSSH client not found')
    command=[ssh,'-N','-T','-p',str(args.ssh_port),'-o','BatchMode=yes',
             '-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=15',
             '-o','ServerAliveCountMax=3','-o','ConnectTimeout=10',
             '-L',f'127.0.0.1:{args.port}:127.0.0.1:{args.port}',args.host]
    stop=folder/'STOP';state=folder/'status.json';log=folder/'tunnel.log'
    delay=2;attempt=0;child=None;job=ChildJob();last_status_error=0
    def status(phase,**fields):
        record=dict(supervisor_pid=os.getpid(),ssh_pid=child.pid if child else None,
                    phase=phase,attempt=attempt,updated_at=time.time(),**fields)
        nonlocal last_status_error
        try:atomic_status(state,record)
        except OSError as exc:
            if time.monotonic()-last_status_error>30:
                note('Status write failed; keeping SSH alive: '+repr(exc));last_status_error=time.monotonic()
    def note(message):
        # Keep logs bounded without touching an open SSH output handle.
        with log.open('a',encoding='utf8') as output:
            output.write(time.strftime('%Y-%m-%d %H:%M:%S ')+message+'\n')
    try:
        while not stop.exists():
            attempt+=1
            if log.exists() and log.stat().st_size>2_000_000:
                log.replace(folder/'tunnel.previous.log')
            note('Starting SSH attempt '+str(attempt));started=time.monotonic()
            with log.open('ab',buffering=0) as output:
                child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=output,stderr=output,
                                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                job.assign(child)
                status('connecting')
                failures=0;unhealthy_since=None
                while child.poll() is None and not stop.exists():
                    phase='connecting';error=None
                    try:
                        http_health(args.port);phase='connected'
                        if failures:note('Dashboard page recovered; existing SSH connection retained')
                        failures=0;unhealthy_since=None
                    except (OSError,ValueError) as exc:
                        failures+=1;error=str(exc)
                        if unhealthy_since is None:unhealthy_since=time.monotonic()
                        if failures==1:note('Dashboard page check failed; retaining SSH during grace: '+error)
                    session_age=time.monotonic()-started
                    unhealthy_age=time.monotonic()-unhealthy_since if unhealthy_since is not None else 0
                    if error and session_age>=45:phase='degraded'
                    status(phase,http_error=error,consecutive_health_failures=failures,
                        health_probe='dashboard-page',session_age_seconds=session_age,
                        unhealthy_seconds=unhealthy_age,startup_grace_seconds=45,health_grace_seconds=90)
                    if should_rebuild(failures,session_age,unhealthy_age):
                        note('Dashboard page unavailable beyond startup/health grace; rebuilding SSH: '+str(error))
                        child.terminate();child.wait(timeout=10);break
                    until=time.monotonic()+5
                    while child.poll() is None and not stop.exists() and time.monotonic()<until:time.sleep(.25)
                if stop.exists():break
                code=child.returncode
            child=None
            if time.monotonic()-started>=60:delay=2
            note(f'SSH exited ({code}); retry in {delay}s');status('retrying',exit_code=code,retry_seconds=delay)
            until=time.monotonic()+delay
            while not stop.exists() and time.monotonic()<until:time.sleep(.25)
            delay=min(delay*2,30)
    except BaseException:
        note('Guardian failed:\n'+traceback.format_exc());raise
    finally:
        if child and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        child=None;status('stopped',reason='stop requested' if stop.exists() else 'guardian exited')
        job.close();lock.close()


if __name__=='__main__':
    try:main()
    except BaseException:
        if '--state-dir' in sys.argv:
            try:
                folder=Path(sys.argv[sys.argv.index('--state-dir')+1]);folder.mkdir(parents=True,exist_ok=True)
                with (folder/'guardian-errors.log').open('a',encoding='utf8') as output:
                    output.write(time.strftime('%Y-%m-%d %H:%M:%S ')+traceback.format_exc()+'\n')
            except OSError:pass
        raise

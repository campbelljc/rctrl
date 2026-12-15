## rctrl

import sys
import json
import errno
import socket
import os, time
import subprocess
import shutil
import threading
import tempfile
from pathlib import Path

import zmq

from paths import *

DEBUG = False

class OpenRCT2StartupError(RuntimeError): pass
class OpenRCT2PortInUseError(OpenRCT2StartupError): pass


class _ProcessOutput:
    """Drain a child pipe continuously, retaining only a bounded diagnostic tail."""
    def __init__(self, pipe):
        self.pipe = pipe
        self.tail = bytearray()
        self.limit = 65536
        self.bytes_received = 0
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._drain, daemon=True)
        self.thread.start()

    def write(self, data):
        with self.lock:
            self.bytes_received += len(data)
            self.tail.extend(data)
            del self.tail[:-self.limit]
        return len(data)

    def _drain(self):
        try:
            shutil.copyfileobj(self.pipe, self, length=8192)
        finally:
            self.pipe.close()

    def read(self):
        with self.lock:
            return bytes(self.tail)


class Bridge:
    def __init__(self, port, headless):
        self.context = zmq.Context()
        self.bound = False
        self.port = port
        self.headless = headless
        self.send_socket = None
        self.rcv_socket = None
        self.rcv_poller = None
        self.rct_process = None
        self._stdout_capture = None
        self._stderr_capture = None

    def get_checkpoint_state(self):
        with tempfile.TemporaryDirectory(prefix="prct-", dir="/tmp") as directory:
            park_path = Path(directory) / "state.park"
            response = self.send_action("save_training_checkpoint", fname=str(park_path))
            metadata = json.loads(response.rstrip(b"\x00"))
            if metadata.get("checkpoint_version") != 1:
                raise RuntimeError(f"OpenRCT2 could not save a training checkpoint: {metadata}")
            return {"park": park_path.read_bytes(), "metadata": metadata}

    def set_checkpoint_state(self, state):
        if state["metadata"].get("checkpoint_version") != 1:
            raise ValueError("Unsupported OpenRCT2 training checkpoint version")
        self.send_action("pause")
        with tempfile.TemporaryDirectory(prefix="prct-", dir="/tmp") as directory:
            park_path = Path(directory) / "state.park"
            metadata_path = Path(directory) / "state.json"
            park_path.write_bytes(state["park"])
            metadata_path.write_text(json.dumps(state["metadata"]))
            response = self.send_action(
                "load_training_checkpoint", fname=str(park_path), state_fname=str(metadata_path),
            )
            metadata = json.loads(response.rstrip(b"\x00"))
            if metadata.get("restored") != 1:
                raise RuntimeError(f"OpenRCT2 could not restore a training checkpoint: {metadata}")

    def bind(self):
        #return
        
        print("Binding to port", self.port, int(self.port)+1)
        self.send_socket = self.context.socket(zmq.CLIENT)
        self.send_socket.connect("tcp://localhost:" + str(self.port))
    
        self.rcv_socket = self.context.socket(zmq.SERVER)
        self.rcv_socket.bind("tcp://*:" + str(int(self.port)+1))
        
        self.rcv_poller = zmq.Poller()
        self.rcv_poller.register(self.rcv_socket, zmq.POLLIN)
        
        # get and discard first message, if any
        socks = dict(self.rcv_poller.poll(100))
        if socks:
            if socks.get(self.rcv_socket) == zmq.POLLIN:
                message = self.rcv_socket.recv()
        else:
            pass
        
        self.bound = True
        
    def unbind(self):
        self._close_sockets()
        self._terminate_rct_process()

    def _close_sockets(self):
        if self.rcv_poller is not None and self.rcv_socket is not None:
            self.rcv_poller.unregister(self.rcv_socket)
        if self.send_socket is not None:
            self.send_socket.close(linger=0)
        if self.rcv_socket is not None:
            self.rcv_socket.close(linger=0)
        if self.context is not None:
            self.context.term()
        self.bound = False
        self.context = None
        self.send_socket = None
        self.rcv_socket = None
        self.rcv_poller = None

    @staticmethod
    def _output_tail(output, limit=4000):
        if output is None:
            return ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        return output[-limit:]

    def _terminate_rct_process(self):
        process = self.rct_process
        if process is None:
            return None, b"", b""
        return_code = process.poll()
        if return_code is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        else:
            process.wait()
        # The readers own the pipes; communicate() would race with them.
        for capture in (self._stdout_capture, self._stderr_capture):
            if capture is not None:
                capture.thread.join(timeout=5)
        stdout, stderr = self.read_output()
        return process.returncode, stdout, stderr

    def read_output(self):
        stdout = self._stdout_capture.read() if self._stdout_capture is not None else b""
        stderr = self._stderr_capture.read() if self._stderr_capture is not None else b""
        return stdout, stderr

    def _raise_timeout(self, operation):
        process_id = self.rct_process.pid
        self._close_sockets()
        return_code, stdout, stderr = self._terminate_rct_process()
        stdout_tail = self._output_tail(stdout)
        stderr_tail = self._output_tail(stderr)
        raise TimeoutError(f"OpenRCT2 timed out during {operation} on port {self.port}; pid={process_id}; return_code={return_code}; stdout_tail={stdout_tail!r}; stderr_tail={stderr_tail!r}")

    def start(self):
        #return

        probe_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe_socket.bind(("0.0.0.0", int(self.port)))
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                raise
            raise OpenRCT2PortInUseError(f"OpenRCT2 port {self.port} is already in use: {error}") from error
        finally:
            probe_socket.close()

        args = [
            RCT_EXECUTABLE,
            PARK_PATH + "Leafy Lake (with path).park", # will be overwritten
            "--port="+self.port,
        ]
        if self.headless:
            args.append("--headless")

        launch_args = args
        if sys.platform.startswith("linux") and not DEBUG:
            guard_path = Path(__file__).resolve().with_name(
                "openrct2_parent_guard.py"
            )
            launch_args = [
                sys.executable,
                str(guard_path),
                "--parent-pid",
                str(os.getpid()),
                *args,
            ]
        
        #print(args)

        if DEBUG:
            self.rct_process = subprocess.Popen(["lldb", "-o", "run", args[0], "--", *args[1:]])
        else:
            #self.rct_process = subprocess.Popen([*args, "--port="+self.port])
            self.rct_process = subprocess.Popen(
                launch_args,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self._stdout_capture = _ProcessOutput(self.rct_process.stdout)
            self._stderr_capture = _ProcessOutput(self.rct_process.stderr)
            startup_deadline = time.monotonic() + 1.0
            while time.monotonic() < startup_deadline:
                if self.rct_process.poll() is not None:
                    process_id = self.rct_process.pid
                    return_code, stdout, stderr = self._terminate_rct_process()
                    raise OpenRCT2StartupError(f"OpenRCT2 exited during startup on port {self.port}; pid={process_id}; return_code={return_code}; stdout_tail={self._output_tail(stdout)!r}; stderr_tail={self._output_tail(stderr)!r}")
                time.sleep(0.05)
        #input("RCT started. Press Enter to continue...")
    
    def get_output(self):
        stdout, stderr = self.read_output()
        print(stdout.decode(errors="replace"))
        print(stderr.decode(errors="replace"))
    
    def send_park(self, park_path, cheats=True, as_scenario=True):
        #return
        
        assert self.bound
    
        start_time = time.time()
        
        assert '"' not in park_path
        if '/' not in park_path:
            park_path = PARK_PATH + park_path
        message = '{"action": "load_park", "path": "' + park_path + '", "as_scenario": ' + str(int(as_scenario)) + ', "use_cheats": ' + str(int(cheats)) + '}'
        #print("Sending(a):", message)
        self.send_socket.send_string(message)
    
        socks = dict(self.rcv_poller.poll(60000))
        if socks:
            if socks.get(self.rcv_socket) == zmq.POLLIN:
                pass
        else:
            self._raise_timeout(f"load_park path={park_path}")
            #if os.path.exists("/Users/jcampbell/Projects/Games/OpenRCT2/build/tracknet/exportX.td9"):
            #    os.rename("/Users/jcampbell/Projects/Games/OpenRCT2/build/tracknet/exportX.td9", fail_path)
            #os.rename(track_path, fail_path)
            #return None #None, time.time() - start_time

        message = self.rcv_socket.recv()
        #print(f"Received reply {message} ]")
        end_time = time.time()
        
        return message
    
    def send_action(self, action, verbose=False, **kwargs):
        #return b'0'
        
        assert self.bound
        start_time = time.time()
        
        d = {
            'action': action,
            **kwargs
        }
        message = str(d).replace("'", '"')
        if DEBUG or verbose:
            print("Sending:", message)

        self.send_socket.send_string(message)

        timeout_s = 20000
        if action == 'run_sim':
            timeout_s = 60000
    
        socks = dict(self.rcv_poller.poll(timeout_s))
        if socks:
            if socks.get(self.rcv_socket) == zmq.POLLIN:
                pass
        else:
            self._raise_timeout(f"action={message}")

        message = self.rcv_socket.recv()
        if DEBUG and 'visit_count' not in action and 'get_available_rides' not in action:
            try:
                print("Received:", json.loads(message))
            except json.JSONDecodeError:
                print("Received:", message)
        end_time = time.time()
        #input(">")
        return message
    
    def capture_rct_window_to_file(self, filename):
        from Quartz import CGWindowListCopyWindowInfo, kCGNullWindowID, kCGWindowListOptionAll
        window_name = 'OpenRCT2'
        window_list = CGWindowListCopyWindowInfo(kCGWindowListOptionAll, kCGNullWindowID)
        for window in window_list:
            try:
                if window_name.lower() in window['kCGWindowOwnerName'].lower() and str(window['kCGWindowStoreType']) == '1':
                    os.system(f"screencapture -l {window['kCGWindowNumber']} \"{filename}\"")
                    break
            except:
                pass
        else:
            raise Exception(f'Window {window_name} not found.')

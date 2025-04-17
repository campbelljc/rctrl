import os, time
import platform
import subprocess

import zmq

from paths import *

class Bridge:
    def __init__(self, port, headless):
        self.context = zmq.Context()
        self.bound = False
        self.port = port
        self.headless = headless

    def bind(self):
        #return
        
        print("Binding")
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
    
    def start(self):
        #return
        
        args = [
            RCT_EXECUTABLE,
            PARK_PATH + "Leafy Lake (with path).park", # will be overwritten
            "--port="+self.port,
        ]
        if self.headless:
            args.append("--headless")

        #print(args)
        #self.rct_process = subprocess.Popen([*args, "--port="+self.port])
        self.rct_process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        #self.rct_process = subprocess.Popen([RCT_EXECUTABLE, "--port="+self.port], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        #self.rct_process = subprocess.Popen([
        #    "lldb", "-o", "run", RCT_EXECUTABLE, "--",
        #    "/Users/jcampbell/Projects/Research/park_gen/pathrl/scenarios_guests_by/_test/Leafy Lake (with path).park",
        #    "--port="+self.port,
        #    "--headless"
        #])
        #self.rct_process = subprocess.Popen(["lldb", RCT_EXECUTABLE])
    
    def get_output(self):
        stdout, stderr = self.rct_process.communicate()

        # Process the output as needed
        print(stdout.decode())
        print(stderr.decode())
    
    def send_park(self, park_path):
        #return
        
        assert self.bound
    
        start_time = time.time()
        
        assert '"' not in park_path
        if '/' not in park_path:
            park_path = PARK_PATH + park_path
        message = '{"action": "load_park", "path": "' + park_path + '"}'
        #print("Sending(a):", message)
        self.send_socket.send_string(message)
    
        socks = dict(self.rcv_poller.poll(20000))
        if socks:
            if socks.get(self.rcv_socket) == zmq.POLLIN:
                pass
        else:
            print("TIMEOUT")
            return "TIMEOUT"

        message = self.rcv_socket.recv()
        #print(f"Received reply {message} ]")
        end_time = time.time()
        
        return message
    
    def send_action(self, action, **kwargs):
        #return b'0'
        
        assert self.bound
        start_time = time.time()
        
        d = {
            'action': action,
            **kwargs
        }
        message = str(d).replace("'", '"')
        #print("Sending:", message)
        
        self.send_socket.send_string(message)

        timeout_s = 20000
        if action == 'run_sim':
            timeout_s = 60000
        elif action == 'load_park':
            timeout_s = 100000
    
        socks = dict(self.rcv_poller.poll(timeout_s))
        if socks:
            if socks.get(self.rcv_socket) == zmq.POLLIN:
                pass
        else:
            print("TIMEOUT")
            input()
            return b"TIMEOUT"

        message = self.rcv_socket.recv()
        #if 'visit_count' not in action and 'get_paths' not in action:
        #    print("Received:", message)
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
    

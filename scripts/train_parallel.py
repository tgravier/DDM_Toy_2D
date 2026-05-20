"""
Train all 3 models in parallel with live progress monitoring
"""
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread
from queue import Queue


def stream_output(process, queue, name):
    try:
        for line in iter(process.stdout.readline, ''):
            if line:
                queue.put((name, line.rstrip()))
    except:
        pass
    finally:
        process.stdout.close()


def train_model(config_name, config_path):
    cmd = [
        "uv", "run", "python", "-m", 
        "scripts.train",
        "--config", config_path
    ]
    
    log_file = Path("outputs/logs") / f"train_{config_name}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True
    )
    
    # Also write to file
    log_handle = open(log_file, "w")
    
    return config_name, process, log_handle, log_file


def main():
    configs = [
        ("mse", "configs/mse.py"),
        ("ddm_mse", "configs/ddm_mse.py"),
        ("ddm", "configs/ddm.py"),
    ]
    
    print("=" * 80)
    print("🚀 Launching 3 model trainings in PARALLEL")
    print("=" * 80)
    print()
    
    processes = {}
    queues = {}
    threads = {}
    
    # Start all processes
    for config_name, config_path in configs:
        name, proc, log_handle, log_file = train_model(config_name, config_path)
        processes[name] = (proc, log_handle, log_file)
        queues[name] = Queue()
        
        # Start thread to read output
        thread = Thread(
            target=stream_output,
            args=(proc, queues[name], name),
            daemon=True
        )
        thread.start()
        threads[name] = thread
        
        print(f"[{name:8}] PID: {proc.pid} - config: {config_path}")
        time.sleep(1)
    
    print()
    print("=" * 80)
    print("📊 LIVE PROGRESS MONITORING (Ctrl+C to stop)")
    print("=" * 80)
    print()
    
    # Monitor and display outputs
    last_status = {name: "" for name in processes.keys()}
    
    try:
        while True:
            for name in processes.keys():
                proc, log_handle, _ = processes[name]
                queue = queues[name]
                
                # Read available output
                output_lines = []
                while not queue.empty():
                    try:
                        _, line = queue.get_nowait()
                        output_lines.append(line)
                        log_handle.write(line + "\n")
                        log_handle.flush()
                    except:
                        break
                
                # Display last line (usually progress)
                if output_lines:
                    last_line = output_lines[-1]
                    last_status[name] = last_line
                    # Truncate long lines for display
                    display_line = last_line[:75]
                    print(f"[{name:8}] {display_line}")
                
                if proc.poll() is not None:
                    retcode = proc.returncode
                    status = "✓ DONE" if retcode == 0 else f"✗ FAILED (exit {retcode})"
                    print(f"[{name:8}] {status}")
            
            all_done = all(
                processes[name][0].poll() is not None 
                for name in processes.keys()
            )
            
            if all_done:
                print()
                print("=" * 80)
                print("✅ All 3 models training complete!")
                print("=" * 80)
                for name, (_, _, log_file) in processes.items():
                    print(f"  [{name}] logs → {log_file}")
                break
            
            time.sleep(1)
    
    except KeyboardInterrupt:
        print("\n\n⏹️  Interrupted! Stopping all processes...")
        for name, (proc, log_handle, _) in processes.items():
            if proc.poll() is None:
                proc.terminate()
                print(f"  Stopped {name}")
            log_handle.close()
        sys.exit(130)
    
    # Cleanup
    for name, (_, log_handle, _) in processes.items():
        log_handle.close()


if __name__ == "__main__":
    main()


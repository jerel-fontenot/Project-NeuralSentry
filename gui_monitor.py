import dearpygui.dearpygui as dpg
import asyncio
import websockets
import json
import threading
import os
from collections import deque

# Setup for the Graph (stores last 60 data points)
MAX_DATA_POINTS = 60
cpu_history = deque([0.0] * MAX_DATA_POINTS, maxlen=MAX_DATA_POINTS)
time_axis = list(range(MAX_DATA_POINTS))

def update_gui(data):
    dpg.set_value("status_indicator", "● ONLINE")
    dpg.configure_item("status_indicator", color=[0, 255, 0])
    
    total_cpu = 0
    for w in data['workers']:
        tag_prefix = f"worker_{w['id']}"
        if dpg.does_item_exist(f"{tag_prefix}_cpu"):
            dpg.set_value(f"{tag_prefix}_cpu", w['cpu'] / 100.0)
            dpg.set_value(f"{tag_prefix}_mem", f"RAM: {w['mem']} MB")
            total_cpu += w['cpu']
            
    # Update Graph
    avg_cpu = total_cpu / len(data['workers']) if data['workers'] else 0
    cpu_history.append(avg_cpu)
    dpg.set_value("cpu_series", [time_axis, list(cpu_history)])
    
    dpg.set_value("shm_text", f"Shared Memory: {data['shm_usage']:.2f} MB")

async def ws_client():
    uri = "ws://127.0.0.1:8000/ws/monitor"
    while True:
        try:
            async with websockets.connect(uri) as ws:
                while True:
                    try:
                        msg = await ws.recv()
                        update_gui(json.loads(msg))
                    except websockets.exceptions.ConnectionClosed:
                        break 
        except Exception:
            if dpg.does_item_exist("status_indicator"):
                dpg.set_value("status_indicator", "○ OFFLINE")
                dpg.configure_item("status_indicator", color=[255, 0, 0])
            await asyncio.sleep(1)

# --- GUI Setup ---
dpg.create_context()

# 1. FIX THE TEXT SIZE: Global Font Scale
# 1.25 to 1.5 is usually the 'sweet spot' for Fedora Workstation
dpg.set_global_font_scale(1.8)

with dpg.window(label="NeuralSentry Real-Time Dashboard", tag="PrimaryWindow"):
    with dpg.group(horizontal=True):
        dpg.add_text("System Status: ")
        dpg.add_text("○ OFFLINE", tag="status_indicator", color=[255, 0, 0])
    
    dpg.add_text("Shared Memory: 0 MB", tag="shm_text")
    dpg.add_separator()
    
    # Worker Section
    num_workers = max(1, (os.cpu_count() or 1) - 1)
    with dpg.collapsing_header(label="Individual Workers", default_open=True):
        for i in range(num_workers):
            dpg.add_text(f"Worker {i}")
            dpg.add_progress_bar(tag=f"worker_{i}_cpu", overlay="CPU %", width=-1)
            dpg.add_text("RAM: 0 MB", tag=f"worker_{i}_mem")
            dpg.add_spacer(height=5)

    dpg.add_separator()
    dpg.add_text("Connection Logs:")
    dpg.add_input_text(multiline=True, tag="debug_log", readonly=True, height=100, width=-1)
    
    # 2. ADD THE GRAPH: Live CPU Tracking
    dpg.add_text("Aggregate Cluster Load (Last 60s)")
    with dpg.plot(label="Inference Load", height=200, width=-1):
        dpg.add_plot_legend()
        dpg.add_plot_axis(dpg.mvXAxis, label="Time (s)", no_tick_labels=True, tag="x_axis")
        with dpg.plot_axis(dpg.mvYAxis, label="Avg CPU %", tag="y_axis"):
            dpg.add_line_series(time_axis, list(cpu_history), label="Total Load", tag="cpu_series")
        dpg.set_axis_limits("y_axis", 0, 100)

async def ws_client():
    uri = "ws://127.0.0.1:8000/ws/monitor"
    def log(msg):
        current_log = dpg.get_value("debug_log")
        dpg.set_value("debug_log", current_log + f"\n{msg}")

    while True:
        try:
            log(f"Attempting connection to {uri}...")
            async with websockets.connect(uri) as ws:
                log("Connected! Awaiting data...")
                while True:
                    try:
                        msg = await ws.recv()
                        update_gui(json.loads(msg))
                    except websockets.exceptions.ConnectionClosed:
                        log("Server closed connection.")
                        break 
        except Exception as e:
            dpg.set_value("status_indicator", "○ OFFLINE")
            dpg.configure_item("status_indicator", color=[255, 0, 0])
            log(f"Connection failed: {type(e).__name__}")
            await asyncio.sleep(2)

dpg.create_viewport(title='NeuralSentry Monitor', width=700, height=900, resizable=True)
dpg.setup_dearpygui()
dpg.show_viewport()
dpg.set_primary_window("PrimaryWindow", True)

threading.Thread(target=lambda: asyncio.run(ws_client()), daemon=True).start()
dpg.start_dearpygui()
dpg.destroy_context()
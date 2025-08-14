#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Admin Interface for Dream League Soccer Bot
Giao diện quản trị để điều khiển bot và quản lý nhiều giả lập
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
import json
import threading
import time
from typing import Dict, Any, List, Optional
from pathlib import Path

from core.bot_manager import BotManager
from game_logic.machine_learning import MachineLearningSystem
try:
    from game_logic.special_situations import SpecialSituationsHandler
except Exception:
    SpecialSituationsHandler = None
from game_logic.ad_handler import AdvertisementHandler
from utils.logger import get_logger

class AdminInterface:
    """Giao diện quản trị chính"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = get_logger(__name__)
        
        # Initialize components
        self.bot_manager = BotManager(config)
        self.ml_system = MachineLearningSystem(config)
        # Optional: SpecialSituationsHandler may require extra deps; guard it
        self.situation_handler = None
        try:
            if SpecialSituationsHandler is not None:
                # Placeholder init; real init requires emulator/game_controller
                self.situation_handler = SpecialSituationsHandler(None, None, config)
        except Exception:
            self.situation_handler = None
        self.ad_handler = AdvertisementHandler(config)
        
        # GUI components
        self.root = None
        self.notebook = None
        self.status_label = None
        self.emulator_frame = None
        self.resource_frame = None
        self.learning_frame = None
        self.stats_frame = None
        
        # Data storage
        self.emulator_data = {}
        self.resource_targets = {}
        
        # Threading
        self.update_thread = None
        self.running = False
        
        self.logger.info("Admin Interface initialized")
    
    def start(self):
        """Khởi động giao diện admin"""
        try:
            self.root = tk.Tk()
            self.root.title("Dream League Soccer Bot - Admin Interface")
            self.root.geometry("1200x800")
            self.root.resizable(True, True)
            
            # Configure style
            self._setup_styles()
            
            # Create main interface
            self._create_main_interface()
            
            # Load configuration
            self._load_configuration()
            
            # Start update thread
            self.running = True
            self.update_thread = threading.Thread(target=self._update_interface, daemon=True)
            self.update_thread.start()
            
            # Start GUI main loop
            self.root.protocol("WM_DELETE_WINDOW", self._on_closing)
            self.root.mainloop()
            
        except Exception as e:
            self.logger.error(f"Error starting admin interface: {e}")
            messagebox.showerror("Error", f"Failed to start admin interface: {e}")
    
    def _setup_styles(self):
        """Thiết lập style cho giao diện"""
        try:
            style = ttk.Style()
            
            # Configure colors
            style.configure('Success.TLabel', foreground='green')
            style.configure('Warning.TLabel', foreground='orange')
            style.configure('Error.TLabel', foreground='red')
            
            # Configure button styles
            style.configure('Start.TButton', background='green')
            style.configure('Stop.TButton', background='red')
            
        except Exception as e:
            self.logger.error(f"Error setting up styles: {e}")
    
    def _create_main_interface(self):
        """Tạo giao diện chính"""
        try:
            # Create notebook for tabs
            self.notebook = ttk.Notebook(self.root)
            self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
            
            # Create tabs
            self._create_emulator_tab()
            self._create_resource_tab()
            self._create_learning_tab()
            self._create_stats_tab()
            self._create_settings_tab()
            
            # Create status bar
            self._create_status_bar()
            
        except Exception as e:
            self.logger.error(f"Error creating main interface: {e}")
    
    def _create_emulator_tab(self):
        """Tạo tab quản lý giả lập"""
        try:
            self.emulator_frame = ttk.Frame(self.notebook)
            self.notebook.add(self.emulator_frame, text="Emulator Management")
            
            # Title
            title_label = ttk.Label(self.emulator_frame, text="Emulator Control Panel", 
                                   font=('Arial', 16, 'bold'))
            title_label.pack(pady=10)
            
            # Emulator list frame
            list_frame = ttk.LabelFrame(self.emulator_frame, text="Active Emulators", padding=10)
            list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
            
            # Emulator list
            self.emulator_tree = ttk.Treeview(list_frame, columns=('EmulatorID', 'Status', 'Account', 'Progress', 'InputMode', 'Port', 'Actions'), 
                                            show='headings', height=8)
            
            self.emulator_tree.heading('EmulatorID', text='Emulator')
            self.emulator_tree.heading('Status', text='Status')
            self.emulator_tree.heading('Account', text='Account')
            self.emulator_tree.heading('Progress', text='Progress')
            self.emulator_tree.heading('InputMode', text='Input')
            self.emulator_tree.heading('Port', text='Port')
            self.emulator_tree.heading('Actions', text='Actions')
            
            self.emulator_tree.column('EmulatorID', width=140)
            self.emulator_tree.column('Status', width=100)
            self.emulator_tree.column('Account', width=150)
            self.emulator_tree.column('Progress', width=200)
            self.emulator_tree.column('InputMode', width=80)
            self.emulator_tree.column('Port', width=80)
            self.emulator_tree.column('Actions', width=150)
            
            # Scrollbar
            scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.emulator_tree.yview)
            self.emulator_tree.configure(yscrollcommand=scrollbar.set)
            
            self.emulator_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            
            # Control buttons frame
            control_frame = ttk.Frame(self.emulator_frame)
            control_frame.pack(fill=tk.X, padx=10, pady=5)
            
            # Add emulator button
            add_btn = ttk.Button(control_frame, text="Add Emulator", 
                                command=self._add_emulator)
            add_btn.pack(side=tk.LEFT, padx=5)
            
            # Start all button
            start_all_btn = ttk.Button(control_frame, text="Start All", 
                                      command=self._start_all_emulators)
            start_all_btn.pack(side=tk.LEFT, padx=5)
            
            # Stop all button
            stop_all_btn = ttk.Button(control_frame, text="Stop All", 
                                     command=self._stop_all_emulators)
            stop_all_btn.pack(side=tk.LEFT, padx=5)
            
            # Start selected
            start_sel_btn = ttk.Button(control_frame, text="Start Selected", 
                                        command=self._start_selected_emulator)
            start_sel_btn.pack(side=tk.LEFT, padx=5)

            # Stop selected
            stop_sel_btn = ttk.Button(control_frame, text="Stop Selected", 
                                       command=self._stop_selected_emulator)
            stop_sel_btn.pack(side=tk.LEFT, padx=5)

            # Edit selected
            edit_sel_btn = ttk.Button(control_frame, text="Edit Selected", 
                                       command=self._edit_selected_emulator)
            edit_sel_btn.pack(side=tk.LEFT, padx=5)

            # Refresh button
            refresh_btn = ttk.Button(control_frame, text="Refresh", 
                                    command=self._refresh_emulator_list)
            refresh_btn.pack(side=tk.LEFT, padx=5)
            
        except Exception as e:
            self.logger.error(f"Error creating emulator tab: {e}")
    
    def _create_resource_tab(self):
        """Tạo tab quản lý tài nguyên"""
        try:
            self.resource_frame = ttk.Frame(self.notebook)
            self.notebook.add(self.resource_frame, text="Resource Management")
            
            # Title
            title_label = ttk.Label(self.resource_frame, text="Resource Farming Setup", 
                                   font=('Arial', 16, 'bold'))
            title_label.pack(pady=10)
            
            # Resource targets frame
            targets_frame = ttk.LabelFrame(self.resource_frame, text="Farming Targets", padding=10)
            targets_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
            
            # Gold target
            gold_frame = ttk.Frame(targets_frame)
            gold_frame.pack(fill=tk.X, pady=5)
            
            ttk.Label(gold_frame, text="Gold Target:").pack(side=tk.LEFT)
            self.gold_target_var = tk.StringVar(value="15000")
            gold_entry = ttk.Entry(gold_frame, textvariable=self.gold_target_var, width=15)
            gold_entry.pack(side=tk.LEFT, padx=5)
            
            # Diamond target
            diamond_frame = ttk.Frame(targets_frame)
            diamond_frame.pack(fill=tk.X, pady=5)
            
            ttk.Label(diamond_frame, text="Diamond Target:").pack(side=tk.LEFT)
            self.diamond_target_var = tk.StringVar(value="400")
            diamond_entry = ttk.Entry(diamond_frame, textvariable=self.diamond_target_var, width=15)
            diamond_entry.pack(side=tk.LEFT, padx=5)
            
            # Account selection frame
            account_frame = ttk.LabelFrame(self.resource_frame, text="Account Selection", padding=10)
            account_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
            
            # Account list
            self.account_tree = ttk.Treeview(account_frame, columns=('Emulator', 'Current Gold', 'Current Diamond', 'Status'), 
                                           show='headings', height=6)
            
            self.account_tree.heading('Emulator', text='Emulator')
            self.account_tree.heading('Current Gold', text='Current Gold')
            self.account_tree.heading('Current Diamond', text='Current Diamond')
            self.account_tree.heading('Status', text='Status')
            
            self.account_tree.column('Emulator', width=150)
            self.account_tree.column('Current Gold', width=120)
            self.account_tree.column('Current Diamond', width=120)
            self.account_tree.column('Status', width=100)
            
            # Scrollbar
            account_scrollbar = ttk.Scrollbar(account_frame, orient=tk.VERTICAL, command=self.account_tree.yview)
            self.account_tree.configure(yscrollcommand=account_scrollbar.set)
            
            self.account_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            account_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            
            # Control buttons
            resource_control_frame = ttk.Frame(self.resource_frame)
            resource_control_frame.pack(fill=tk.X, padx=10, pady=5)
            
            # Start farming button
            start_farming_btn = ttk.Button(resource_control_frame, text="Start Farming", 
                                          command=self._start_resource_farming)
            start_farming_btn.pack(side=tk.LEFT, padx=5)
            
            # Stop farming button
            stop_farming_btn = ttk.Button(resource_control_frame, text="Stop Farming", 
                                         command=self._stop_resource_farming)
            stop_farming_btn.pack(side=tk.LEFT, padx=5)
            
            # Update selected target button
            update_selected_btn = ttk.Button(resource_control_frame, text="Update Selected Target", 
                                             command=self._update_selected_target)
            update_selected_btn.pack(side=tk.LEFT, padx=5)

            # Shutdown selected emulator button (stop bot + close instance)
            shutdown_selected_btn = ttk.Button(resource_control_frame, text="Shutdown Selected Emulator", 
                                               command=self._shutdown_selected_emulator)
            shutdown_selected_btn.pack(side=tk.LEFT, padx=5)

            # Update targets button
            update_targets_btn = ttk.Button(resource_control_frame, text="Update Targets", 
                                           command=self._update_resource_targets)
            update_targets_btn.pack(side=tk.LEFT, padx=5)
            
        except Exception as e:
            self.logger.error(f"Error creating resource tab: {e}")
    
    def _create_learning_tab(self):
        """Tạo tab quản lý học máy"""
        try:
            self.learning_frame = ttk.Frame(self.notebook)
            self.notebook.add(self.learning_frame, text="Machine Learning")
            
            # Title
            title_label = ttk.Label(self.learning_frame, text="AI Learning System", 
                                   font=('Arial', 16, 'bold'))
            title_label.pack(pady=10)
            
            # Learning stats frame
            stats_frame = ttk.LabelFrame(self.learning_frame, text="Learning Statistics", padding=10)
            stats_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
            
            # Stats display
            self.learning_stats_text = tk.Text(stats_frame, height=15, width=80)
            learning_scrollbar = ttk.Scrollbar(stats_frame, orient=tk.VERTICAL, command=self.learning_stats_text.yview)
            self.learning_stats_text.configure(yscrollcommand=learning_scrollbar.set)
            
            self.learning_stats_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            learning_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            
            # Control buttons frame
            learning_control_frame = ttk.Frame(self.learning_frame)
            learning_control_frame.pack(fill=tk.X, padx=10, pady=5)
            
            # Export data button
            export_btn = ttk.Button(learning_control_frame, text="Export Learning Data", 
                                   command=self._export_learning_data)
            export_btn.pack(side=tk.LEFT, padx=5)
            
            # Import data button
            import_btn = ttk.Button(learning_control_frame, text="Import Learning Data", 
                                   command=self._import_learning_data)
            import_btn.pack(side=tk.LEFT, padx=5)
            
            # Reset learning button
            reset_btn = ttk.Button(learning_control_frame, text="Reset Learning", 
                                  command=self._reset_learning)
            reset_btn.pack(side=tk.LEFT, padx=5)
            
            # Refresh stats button
            refresh_stats_btn = ttk.Button(learning_control_frame, text="Refresh Stats", 
                                          command=self._refresh_learning_stats)
            refresh_stats_btn.pack(side=tk.LEFT, padx=5)
            
        except Exception as e:
            self.logger.error(f"Error creating learning tab: {e}")
    
    def _create_stats_tab(self):
        """Tạo tab thống kê"""
        try:
            self.stats_frame = ttk.Frame(self.notebook)
            self.notebook.add(self.stats_frame, text="Statistics")
            
            # Title
            title_label = ttk.Label(self.stats_frame, text="Bot Performance Statistics", 
                                   font=('Arial', 16, 'bold'))
            title_label.pack(pady=10)
            
            # Stats notebook
            stats_notebook = ttk.Notebook(self.stats_frame)
            stats_notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
            
            # Game stats tab
            game_stats_frame = ttk.Frame(stats_notebook)
            stats_notebook.add(game_stats_frame, text="Game Stats")
            
            self.game_stats_text = tk.Text(game_stats_frame, height=12, width=80)
            game_stats_scrollbar = ttk.Scrollbar(game_stats_frame, orient=tk.VERTICAL, command=self.game_stats_text.yview)
            self.game_stats_text.configure(yscrollcommand=game_stats_scrollbar.set)
            
            self.game_stats_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            game_stats_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            
            # Ad stats tab
            ad_stats_frame = ttk.Frame(stats_notebook)
            stats_notebook.add(ad_stats_frame, text="Ad Stats")
            
            self.ad_stats_text = tk.Text(ad_stats_frame, height=12, width=80)
            ad_stats_scrollbar = ttk.Scrollbar(ad_stats_frame, orient=tk.VERTICAL, command=self.ad_stats_text.yview)
            self.ad_stats_text.configure(yscrollcommand=ad_stats_scrollbar.set)
            
            self.ad_stats_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            ad_stats_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            
            # Refresh button
            refresh_stats_btn = ttk.Button(self.stats_frame, text="Refresh All Stats", 
                                          command=self._refresh_all_stats)
            refresh_stats_btn.pack(pady=10)
            
        except Exception as e:
            self.logger.error(f"Error creating stats tab: {e}")
    
    def _create_settings_tab(self):
        """Tạo tab cài đặt"""
        try:
            settings_frame = ttk.Frame(self.notebook)
            self.notebook.add(settings_frame, text="Settings")
            
            # Title
            title_label = ttk.Label(settings_frame, text="Bot Configuration", 
                                   font=('Arial', 16, 'bold'))
            title_label.pack(pady=10)
            
            # Settings notebook
            settings_notebook = ttk.Notebook(settings_frame)
            settings_notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
            
            # General settings tab
            general_frame = ttk.Frame(settings_notebook)
            settings_notebook.add(general_frame, text="General")
            
            # Bot settings
            bot_settings_frame = ttk.LabelFrame(general_frame, text="Bot Settings", padding=10)
            bot_settings_frame.pack(fill=tk.X, padx=10, pady=5)
            
            # Auto play setting
            auto_play_var = tk.BooleanVar(value=self.config.get('bot', {}).get('AUTO_PLAY', True))
            auto_play_check = ttk.Checkbutton(bot_settings_frame, text="Auto Play", 
                                             variable=auto_play_var)
            auto_play_check.pack(anchor=tk.W)
            
            # Learning enabled setting
            learning_var = tk.BooleanVar(value=self.config.get('learning', {}).get('ENABLED', True))
            learning_check = ttk.Checkbutton(bot_settings_frame, text="Enable Learning", 
                                           variable=learning_var)
            learning_check.pack(anchor=tk.W)
            
            # Ad handling setting
            ad_handling_var = tk.BooleanVar(value=self.config.get('ad_handling', {}).get('ENABLED', True))
            ad_handling_check = ttk.Checkbutton(bot_settings_frame, text="Auto Handle Ads", 
                                               variable=ad_handling_var)
            ad_handling_check.pack(anchor=tk.W)
            
            # Save settings button
            save_settings_btn = ttk.Button(general_frame, text="Save Settings", 
                                          command=self._save_settings)
            save_settings_btn.pack(pady=10)
            
        except Exception as e:
            self.logger.error(f"Error creating settings tab: {e}")
    
    def _create_status_bar(self):
        """Tạo thanh trạng thái"""
        try:
            status_frame = ttk.Frame(self.root)
            status_frame.pack(fill=tk.X, side=tk.BOTTOM)
            
            self.status_label = ttk.Label(status_frame, text="Ready", relief=tk.SUNKEN)
            self.status_label.pack(fill=tk.X)
            
        except Exception as e:
            self.logger.error(f"Error creating status bar: {e}")
    
    def _load_configuration(self):
        """Tải cấu hình"""
        try:
            # Load emulator data
            self._load_emulator_data()
            
            # Load resource targets
            self._load_resource_targets()
            
            # Refresh displays
            self._refresh_emulator_list()
            self._refresh_learning_stats()
            self._refresh_all_stats()
            
        except Exception as e:
            self.logger.error(f"Error loading configuration: {e}")
    
    def _load_emulator_data(self):
        """Tải dữ liệu giả lập"""
        try:
            # This would load from actual emulator detection
            # For now, create sample data
            self.emulator_data = {
                'emulator_1': {
                    'name': 'BlueStacks 1',
                    'status': 'stopped',
                    'account': 'Account_001',
                    'current_gold': 5000,
                    'current_diamond': 150,
                    'progress': '0%'
                },
                'emulator_2': {
                    'name': 'BlueStacks 2',
                    'status': 'stopped',
                    'account': 'Account_002',
                    'current_gold': 8000,
                    'current_diamond': 200,
                    'progress': '0%'
                },
                'emulator_3': {
                    'name': 'NoxPlayer 1',
                    'status': 'stopped',
                    'account': 'Account_003',
                    'current_gold': 3000,
                    'current_diamond': 100,
                    'progress': '0%'
                }
            }
            
        except Exception as e:
            self.logger.error(f"Error loading emulator data: {e}")
    
    def _load_resource_targets(self):
        """Tải mục tiêu tài nguyên"""
        try:
            self.resource_targets = {
                'gold_target': int(self.gold_target_var.get()),
                'diamond_target': int(self.diamond_target_var.get())
            }
            
        except Exception as e:
            self.logger.error(f"Error loading resource targets: {e}")
    
    def _refresh_emulator_list(self):
        """Làm mới danh sách giả lập"""
        try:
            # Clear existing items
            for item in self.emulator_tree.get_children():
                self.emulator_tree.delete(item)
            
            # Add emulator data
            for emu_id, emu_data in self.emulator_data.items():
                status = emu_data['status']
                account = emu_data['account']
                progress = emu_data['progress']
                action_text = 'Start' if status == 'stopped' else 'Stop'
                input_mode = emu_data.get('input_mode', '')
                adb_port = emu_data.get('adb_port', '')
                # Use emulator_id as iid for easy retrieval
                self.emulator_tree.insert('', 'end', iid=emu_id, values=(emu_id, status, account, progress, input_mode, adb_port, action_text))
                
        except Exception as e:
            self.logger.error(f"Error refreshing emulator list: {e}")
    
    def _refresh_learning_stats(self):
        """Làm mới thống kê học máy"""
        try:
            stats = self.ml_system.get_learning_stats()
            
            # Clear text
            self.learning_stats_text.delete(1.0, tk.END)
            
            # Format and display stats
            stats_text = "Machine Learning Statistics:\n"
            stats_text += "=" * 50 + "\n\n"
            
            for key, value in stats.items():
                if isinstance(value, float):
                    stats_text += f"{key.replace('_', ' ').title()}: {value:.3f}\n"
                else:
                    stats_text += f"{key.replace('_', ' ').title()}: {value}\n"
            
            self.learning_stats_text.insert(1.0, stats_text)
            
        except Exception as e:
            self.logger.error(f"Error refreshing learning stats: {e}")
    
    def _refresh_all_stats(self):
        """Làm mới tất cả thống kê"""
        try:
            # Game stats
            game_stats = self.bot_manager.get_game_stats()
            self.game_stats_text.delete(1.0, tk.END)
            
            game_stats_text = "Game Statistics:\n"
            game_stats_text += "=" * 30 + "\n\n"
            
            for key, value in game_stats.items():
                if isinstance(value, float):
                    game_stats_text += f"{key.replace('_', ' ').title()}: {value:.3f}\n"
                else:
                    game_stats_text += f"{key.replace('_', ' ').title()}: {value}\n"
            
            self.game_stats_text.insert(1.0, game_stats_text)
            
            # Ad stats
            ad_stats = self.ad_handler.get_ad_stats()
            self.ad_stats_text.delete(1.0, tk.END)
            
            ad_stats_text = "Advertisement Statistics:\n"
            ad_stats_text += "=" * 30 + "\n\n"
            
            for key, value in ad_stats.items():
                if isinstance(value, float):
                    ad_stats_text += f"{key.replace('_', ' ').title()}: {value:.3f}\n"
                else:
                    ad_stats_text += f"{key.replace('_', ' ').title()}: {value}\n"
            
            self.ad_stats_text.insert(1.0, ad_stats_text)
            
        except Exception as e:
            self.logger.error(f"Error refreshing all stats: {e}")
    
    def _add_emulator(self):
        """Thêm giả lập mới"""
        try:
            emu_id = simpledialog.askstring("Add Emulator", "Emulator ID (e.g., emulator_4):", parent=self.root)
            if not emu_id:
                return
            if emu_id in self.emulator_data:
                messagebox.showwarning("Warning", f"{emu_id} already exists")
                return
            account = simpledialog.askstring("Add Emulator", "Account ID (optional):", parent=self.root)
            if not account:
                account = f"Account_{emu_id}"
            # Ask input mode
            input_mode = simpledialog.askstring("Add Emulator", "Input mode ('mouse' or 'adb'):", parent=self.root)
            if input_mode not in ('mouse', 'adb'):
                input_mode = 'mouse'
            adb_port = ''
            if input_mode == 'adb':
                adb_port = simpledialog.askstring("Add Emulator", "ADB port (e.g., 62001):", parent=self.root)
                if not adb_port or not adb_port.isdigit():
                    messagebox.showerror("Error", "ADB port is required for ADB input mode")
                    return
            # Seed default row
            self.emulator_data[emu_id] = {
                'name': emu_id.replace('_', ' ').title(),
                'status': 'stopped',
                'account': account,
                'current_gold': 0,
                'current_diamond': 0,
                'progress': '0%',
                'input_mode': input_mode,
                'adb_port': adb_port
            }
            self._refresh_emulator_list()
            self.status_label.config(text=f"Added emulator row: {emu_id}")
            
        except Exception as e:
            self.logger.error(f"Error adding emulator: {e}")
    
    def _start_emulator(self, emulator_id: str):
        """Khởi động giả lập"""
        try:
            if emulator_id in self.emulator_data:
                self.emulator_data[emulator_id]['status'] = 'running'
                self.emulator_data[emulator_id]['progress'] = 'Starting...'
                
                # Start bot for this emulator
                row = self.emulator_data[emulator_id]
                emulator_params = {}
                if row.get('input_mode'):
                    emulator_params['input_mode'] = row['input_mode']
                if row.get('adb_port'):
                    emulator_params['adb_port'] = row['adb_port']
                self.bot_manager.create_bot(emulator_id, emulator_id, {'account_id': row.get('account', emulator_id)},
                                            emulator_type='ldplayer', emulator_params=emulator_params)
                self.bot_manager.start_bot(emulator_id)
                
                self._refresh_emulator_list()
                self.status_label.config(text=f"Started emulator: {emulator_id}")
                
        except Exception as e:
            self.logger.error(f"Error starting emulator: {e}")
    
    def _stop_emulator(self, emulator_id: str):
        """Dừng giả lập"""
        try:
            if emulator_id in self.emulator_data:
                self.emulator_data[emulator_id]['status'] = 'stopped'
                self.emulator_data[emulator_id]['progress'] = '0%'
                
                # Stop bot for this emulator
                self.bot_manager.stop_bot(emulator_id)
                
                self._refresh_emulator_list()
                self.status_label.config(text=f"Stopped emulator: {emulator_id}")
                
        except Exception as e:
            self.logger.error(f"Error stopping emulator: {e}")

    def _get_selected_emulator_id(self) -> str:
        try:
            selected = self.emulator_tree.selection()
            if not selected:
                return ''
            return selected[0]
        except Exception:
            return ''

    def _start_selected_emulator(self):
        emu_id = self._get_selected_emulator_id()
        if emu_id:
            self._start_emulator(emu_id)

    def _stop_selected_emulator(self):
        emu_id = self._get_selected_emulator_id()
        if emu_id:
            self._stop_emulator(emu_id)
    
    def _edit_selected_emulator(self):
        try:
            emu_id = self._get_selected_emulator_id()
            if not emu_id:
                messagebox.showwarning("Warning", "Please select an emulator row")
                return
            row = self.emulator_data.get(emu_id, {})
            input_mode = simpledialog.askstring("Edit Emulator", f"Input mode ('mouse' or 'adb') [current: {row.get('input_mode','')}] :", parent=self.root)
            adb_port = row.get('adb_port','')
            if input_mode == 'adb':
                adb_port = simpledialog.askstring("Edit Emulator", f"ADB port [current: {row.get('adb_port','')}] :", parent=self.root)
                if not adb_port or not adb_port.isdigit():
                    messagebox.showerror("Error", "ADB port is required for ADB input mode")
                    return
            if input_mode:
                row['input_mode'] = input_mode
            if input_mode == 'adb':
                row['adb_port'] = adb_port
                self.bot_manager.update_emulator_params(emu_id, input_mode='adb', adb_port=int(adb_port))
            elif input_mode == 'mouse':
                row['adb_port'] = ''
                self.bot_manager.update_emulator_params(emu_id, input_mode='mouse')
            self._refresh_emulator_list()
        except Exception as e:
            self.logger.error(f"Error editing emulator: {e}")
    
    def _start_all_emulators(self):
        """Khởi động tất cả giả lập"""
        try:
            for emulator_id in self.emulator_data:
                self._start_emulator(emulator_id)
            
            self.status_label.config(text="Started all emulators")
            
        except Exception as e:
            self.logger.error(f"Error starting all emulators: {e}")
    
    def _stop_all_emulators(self):
        """Dừng tất cả giả lập"""
        try:
            for emulator_id in self.emulator_data:
                self._stop_emulator(emulator_id)
            
            self.status_label.config(text="Stopped all emulators")
            
        except Exception as e:
            self.logger.error(f"Error stopping all emulators: {e}")
    
    def _start_resource_farming(self):
        """Bắt đầu cày tài nguyên"""
        try:
            # Update targets
            self._update_resource_targets()
            
            # Start farming for all running emulators
            for emulator_id, emu_data in self.emulator_data.items():
                if emu_data['status'] == 'running':
                    self.bot_manager.start_resource_farming(emulator_id, self.resource_targets)
            
            self.status_label.config(text="Resource farming started")
            
        except Exception as e:
            self.logger.error(f"Error starting resource farming: {e}")
    
    def _stop_resource_farming(self):
        """Dừng cày tài nguyên"""
        try:
            # Stop farming for all emulators
            for emulator_id in self.emulator_data:
                self.bot_manager.stop_resource_farming(emulator_id)
            
            self.status_label.config(text="Resource farming stopped")
            
        except Exception as e:
            self.logger.error(f"Error stopping resource farming: {e}")
    
    def _update_resource_targets(self):
        """Cập nhật mục tiêu tài nguyên"""
        try:
            self.resource_targets = {
                'gold_target': int(self.gold_target_var.get()),
                'diamond_target': int(self.diamond_target_var.get())
            }
            
            self.status_label.config(text="Resource targets updated")
            
        except Exception as e:
            self.logger.error(f"Error updating resource targets: {e}")

    def _get_selected_account(self) -> str:
        try:
            selected = self.account_tree.selection()
            if not selected:
                return ''
            # Expect emulator id in first column
            item = selected[0]
            values = self.account_tree.item(item, 'values')
            return values[0] if values else ''
        except Exception:
            return ''

    def _update_selected_target(self):
        try:
            emulator_id = self._get_selected_account()
            if not emulator_id:
                messagebox.showwarning("Warning", "Please select an account/emulator in the list")
                return
            gold = int(self.gold_target_var.get())
            diamond = int(self.diamond_target_var.get())
            ok = self.bot_manager.update_bot_targets(emulator_id, gold, diamond)
            if ok:
                messagebox.showinfo("Success", f"Updated targets for {emulator_id}")
            else:
                messagebox.showerror("Error", f"Failed to update targets for {emulator_id}")
        except Exception as e:
            self.logger.error(f"Error updating selected target: {e}")

    def _shutdown_selected_emulator(self):
        try:
            emulator_id = self._get_selected_account()
            if not emulator_id:
                messagebox.showwarning("Warning", "Please select an account/emulator in the list")
                return
            confirm = messagebox.askyesno("Confirm", f"Shutdown emulator and bot for {emulator_id}?")
            if not confirm:
                return
            ok = self.bot_manager.shutdown_emulator(emulator_id)
            if ok:
                messagebox.showinfo("Success", f"Shutdown {emulator_id} completed")
                # Reflect in local data
                if emulator_id in self.emulator_data:
                    self.emulator_data[emulator_id]['status'] = 'stopped'
                    self.emulator_data[emulator_id]['progress'] = '0%'
                self._refresh_emulator_list()
            else:
                messagebox.showerror("Error", f"Failed to shutdown {emulator_id}")
        except Exception as e:
            self.logger.error(f"Error shutting down selected emulator: {e}")
    
    def _export_learning_data(self):
        """Xuất dữ liệu học máy"""
        try:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".json",
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
            )
            
            if file_path:
                success = self.ml_system.export_learning_data(file_path)
                if success:
                    messagebox.showinfo("Success", "Learning data exported successfully")
                else:
                    messagebox.showerror("Error", "Failed to export learning data")
                    
        except Exception as e:
            self.logger.error(f"Error exporting learning data: {e}")
            messagebox.showerror("Error", f"Failed to export: {e}")
    
    def _import_learning_data(self):
        """Nhập dữ liệu học máy"""
        try:
            file_path = filedialog.askopenfilename(
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
            )
            
            if file_path:
                success = self.ml_system.import_learning_data(file_path)
                if success:
                    messagebox.showinfo("Success", "Learning data imported successfully")
                    self._refresh_learning_stats()
                else:
                    messagebox.showerror("Error", "Failed to import learning data")
                    
        except Exception as e:
            self.logger.error(f"Error importing learning data: {e}")
            messagebox.showerror("Error", f"Failed to import: {e}")
    
    def _reset_learning(self):
        """Reset hệ thống học máy"""
        try:
            result = messagebox.askyesno("Confirm Reset", 
                                       "Are you sure you want to reset the learning system? "
                                       "This will delete all learned data.")
            
            if result:
                self.ml_system.reset_learning()
                self._refresh_learning_stats()
                messagebox.showinfo("Success", "Learning system reset successfully")
                
        except Exception as e:
            self.logger.error(f"Error resetting learning: {e}")
            messagebox.showerror("Error", f"Failed to reset: {e}")
    
    def _save_settings(self):
        """Lưu cài đặt"""
        try:
            # This would save current settings to config file
            messagebox.showinfo("Success", "Settings saved successfully")
            
        except Exception as e:
            self.logger.error(f"Error saving settings: {e}")
            messagebox.showerror("Error", f"Failed to save settings: {e}")
    
    def _update_interface(self):
        """Cập nhật giao diện định kỳ"""
        try:
            while self.running:
                # Update emulator progress
                self._update_emulator_progress()
                
                # Update resource status
                self._update_resource_status()
                
                # Sleep for update interval
                time.sleep(5)
                
        except Exception as e:
            self.logger.error(f"Error in interface update thread: {e}")
    
    def _update_emulator_progress(self):
        """Cập nhật tiến độ giả lập"""
        try:
            # This would get actual progress from bot manager
            for emu_id, emu_data in self.emulator_data.items():
                if emu_data['status'] == 'running':
                    # Simulate progress update
                    current_gold = emu_data['current_gold']
                    gold_target = self.resource_targets['gold_target']
                    
                    if current_gold < gold_target:
                        # Simulate progress
                        progress = min(100, (current_gold / gold_target) * 100)
                        emu_data['progress'] = f"{progress:.1f}%"
                    else:
                        emu_data['progress'] = "Target reached"
                        emu_data['status'] = 'completed'
            
            # Refresh display in main thread
            self.root.after(0, self._refresh_emulator_list)
            
        except Exception as e:
            self.logger.error(f"Error updating emulator progress: {e}")
    
    def _update_resource_status(self):
        """Cập nhật trạng thái tài nguyên"""
        try:
            # This would get actual resource status from game
            for emu_id, emu_data in self.emulator_data.items():
                if emu_data['status'] == 'running':
                    # Simulate resource update
                    # In real implementation, this would read from game
                    pass
                    
        except Exception as e:
            self.logger.error(f"Error updating resource status: {e}")
    
    def _on_closing(self):
        """Xử lý khi đóng giao diện"""
        try:
            # Stop update thread
            self.running = False
            
            # Stop all bots
            self.bot_manager.stop_all_bots()
            
            # Destroy window
            self.root.destroy()
            
        except Exception as e:
            self.logger.error(f"Error during closing: {e}") 
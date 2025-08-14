#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Performance monitoring utilities for DLS Auto Bot
"""

import time
import threading
import psutil
import os
from typing import Dict, Any, Optional
from datetime import datetime, timedelta
from pathlib import Path

from utils.logger import get_logger

class PerformanceMonitor:
    """Monitors system performance and resource usage"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = get_logger(__name__)
        
        # Performance thresholds (config is expected to be a flat dict of PERFORMANCE_CONFIG)
        self.memory_threshold = config.get('memory_threshold', 0.8)
        self.cpu_threshold = config.get('cpu_threshold', 0.9)
        self.disk_threshold = config.get('disk_threshold', 0.9)
        
        # Monitoring state
        self.is_monitoring = False
        self.monitor_thread = None
        self.metrics_interval = config.get('metrics_interval', 60)
        
        # Performance data
        self.performance_history = []
        self.max_history_size = 1000
        
        # Alert callbacks
        self.alert_callbacks = []
        
        self.logger.info("Performance Monitor initialized")
    
    def start_monitoring(self):
        """Start performance monitoring"""
        if self.is_monitoring:
            self.logger.warning("Performance monitoring already started")
            return
        
        self.is_monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        
        self.logger.info("Performance monitoring started")
    
    def stop_monitoring(self):
        """Stop performance monitoring"""
        if not self.is_monitoring:
            return
        
        self.is_monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=5)
        
        self.logger.info("Performance monitoring stopped")
    
    def add_alert_callback(self, callback):
        """Add alert callback function"""
        self.alert_callbacks.append(callback)
    
    def get_current_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics"""
        try:
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=1)
            
            # Memory usage
            memory = psutil.virtual_memory()
            memory_percent = memory.percent / 100.0
            
            # Disk usage
            disk = psutil.disk_usage('/')
            disk_percent = disk.percent / 100.0
            
            # Network usage
            network = psutil.net_io_counters()
            
            # Process info
            current_process = psutil.Process()
            process_memory = current_process.memory_info()
            process_cpu = current_process.cpu_percent()
            
            metrics = {
                'timestamp': datetime.now().isoformat(),
                'cpu': {
                    'system_percent': cpu_percent,
                    'process_percent': process_cpu
                },
                'memory': {
                    'system_percent': memory_percent,
                    'system_used': memory.used,
                    'system_total': memory.total,
                    'process_rss': process_memory.rss,
                    'process_vms': process_memory.vms
                },
                'disk': {
                    'percent': disk_percent,
                    'used': disk.used,
                    'total': disk.total,
                    'free': disk.free
                },
                'network': {
                    'bytes_sent': network.bytes_sent,
                    'bytes_recv': network.bytes_recv,
                    'packets_sent': network.packets_sent,
                    'packets_recv': network.packets_recv
                }
            }
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error getting performance metrics: {e}")
            return {}
    
    def _monitor_loop(self):
        """Main monitoring loop"""
        while self.is_monitoring:
            try:
                # Get current metrics
                metrics = self.get_current_metrics()
                
                if metrics:
                    # Store metrics
                    self._store_metrics(metrics)
                    
                    # Check thresholds and trigger alerts
                    self._check_thresholds(metrics)
                
                # Wait for next interval
                time.sleep(self.metrics_interval)
                
            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
                time.sleep(5)
    
    def _store_metrics(self, metrics: Dict[str, Any]):
        """Store performance metrics"""
        try:
            self.performance_history.append(metrics)
            
            # Limit history size
            if len(self.performance_history) > self.max_history_size:
                self.performance_history.pop(0)
                
        except Exception as e:
            self.logger.error(f"Error storing metrics: {e}")
    
    def _check_thresholds(self, metrics: Dict[str, Any]):
        """Check performance thresholds and trigger alerts"""
        try:
            alerts = []
            
            # Check memory threshold
            if metrics.get('memory', {}).get('system_percent', 0) > self.memory_threshold:
                alerts.append({
                    'type': 'memory',
                    'level': 'warning',
                    'message': f"High memory usage: {metrics['memory']['system_percent']:.1%}",
                    'value': metrics['memory']['system_percent']
                })
            
            # Check CPU threshold
            if metrics.get('cpu', {}).get('system_percent', 0) > self.cpu_threshold:
                alerts.append({
                    'type': 'cpu',
                    'level': 'warning',
                    'message': f"High CPU usage: {metrics['cpu']['system_percent']:.1%}",
                    'value': metrics['cpu']['system_percent']
                })
            
            # Check disk threshold
            if metrics.get('disk', {}).get('percent', 0) > self.disk_threshold:
                alerts.append({
                    'type': 'disk',
                    'level': 'warning',
                    'message': f"High disk usage: {metrics['disk']['percent']:.1%}",
                    'value': metrics['disk']['percent']
                })
            
            # Trigger alerts
            for alert in alerts:
                self._trigger_alert(alert)
                
        except Exception as e:
            self.logger.error(f"Error checking thresholds: {e}")
    
    def _trigger_alert(self, alert: Dict[str, Any]):
        """Trigger performance alert"""
        try:
            self.logger.warning(f"Performance Alert: {alert['message']}")
            
            # Call alert callbacks
            for callback in self.alert_callbacks:
                try:
                    callback(alert)
                except Exception as e:
                    self.logger.error(f"Error in alert callback: {e}")
                    
        except Exception as e:
            self.logger.error(f"Error triggering alert: {e}")
    
    def get_performance_summary(self, hours: int = 24) -> Dict[str, Any]:
        """Get performance summary for the last N hours"""
        try:
            cutoff_time = datetime.now() - timedelta(hours=hours)
            
            # Filter metrics by time
            recent_metrics = [
                m for m in self.performance_history
                if datetime.fromisoformat(m['timestamp']) > cutoff_time
            ]
            
            if not recent_metrics:
                return {}
            
            # Calculate averages
            cpu_values = [m['cpu']['system_percent'] for m in recent_metrics]
            memory_values = [m['memory']['system_percent'] for m in recent_metrics]
            disk_values = [m['disk']['percent'] for m in recent_metrics]
            
            summary = {
                'period_hours': hours,
                'metrics_count': len(recent_metrics),
                'cpu': {
                    'average': sum(cpu_values) / len(cpu_values),
                    'max': max(cpu_values),
                    'min': min(cpu_values)
                },
                'memory': {
                    'average': sum(memory_values) / len(memory_values),
                    'max': max(memory_values),
                    'min': min(memory_values)
                },
                'disk': {
                    'average': sum(disk_values) / len(disk_values),
                    'max': max(disk_values),
                    'min': min(disk_values)
                }
            }
            
            return summary
            
        except Exception as e:
            self.logger.error(f"Error getting performance summary: {e}")
            return {}
    
    def export_metrics(self, file_path: str) -> bool:
        """Export performance metrics to file"""
        try:
            import json
            
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(self.performance_history, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Performance metrics exported to: {file_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error exporting metrics: {e}")
            return False
    
    def clear_history(self):
        """Clear performance history"""
        self.performance_history.clear()
        self.logger.info("Performance history cleared")
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get system information"""
        try:
            info = {
                'platform': os.name,
                'python_version': f"{os.sys.version_info.major}.{os.sys.version_info.minor}.{os.sys.version_info.micro}",
                'cpu_count': psutil.cpu_count(),
                'cpu_freq': psutil.cpu_freq()._asdict() if psutil.cpu_freq() else None,
                'memory_total': psutil.virtual_memory().total,
                'disk_partitions': [p._asdict() for p in psutil.disk_partitions()],
                'boot_time': datetime.fromtimestamp(psutil.boot_time()).isoformat()
            }
            
            return info
            
        except Exception as e:
            self.logger.error(f"Error getting system info: {e}")
            return {} 
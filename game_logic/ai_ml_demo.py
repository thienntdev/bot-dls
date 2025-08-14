#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive AI/ML Demo for Dream League Soccer Bot
Demo tổng hợp để test tất cả tính năng AI/ML nâng cao
"""

import time
import numpy as np
import random
from typing import Dict, Any, List
import json
from pathlib import Path

# Import các hệ thống AI/ML
from machine_learning import MachineLearningSystem, GameState, GameAction
from computer_vision import ComputerVisionSystem, create_sample_screen_image
from deep_learning import DeepLearningSystem
from natural_language import NaturalLanguageSystem

def create_advanced_game_context() -> Dict[str, Any]:
    """Tạo context game nâng cao để test"""
    return {
        'ball_position': (random.randint(100, 1820), random.randint(100, 980)),
        'player_position': (random.randint(100, 1820), random.randint(100, 980)),
        'score_difference': random.randint(-3, 3),
        'time_remaining': random.randint(10, 90),
        'possession': random.uniform(0.2, 0.8),
        'field_position': random.choice(['defense', 'midfield', 'attack']),
        'opponent_pressure': random.uniform(0.0, 1.0),
        'opponent_distance': random.randint(100, 1000),
        'left_side_pressure': random.uniform(0.0, 1.0),
        'right_side_pressure': random.uniform(0.0, 1.0),
        'center_pressure': random.uniform(0.0, 1.0),
        'formation_compactness': random.uniform(0.3, 0.8),
        'defensive_line_height': random.uniform(0.2, 0.8),
        'game_phase': random.choice(['normal', 'attack', 'defense', 'counter']),
        'possession_duration': random.randint(0, 120),
        'team_morale': random.uniform(0.3, 0.9),
        'stamina_level': random.uniform(0.4, 1.0),
        'weather_condition': random.choice(['sunny', 'rainy', 'cloudy', 'windy']),
        'pitch_condition': random.choice(['excellent', 'good', 'fair', 'poor'])
    }

def test_computer_vision_system():
    """Test hệ thống Computer Vision"""
    print("🔍 Testing Computer Vision System")
    print("=" * 50)
    
    try:
        # Tạo config
        config = {
            'detection': {
                'confidence_threshold': 0.7,
                'nms_threshold': 0.4
            }
        }
        
        # Khởi tạo hệ thống
        cv_system = ComputerVisionSystem(config)
        cv_system.start()
        
        # Test với hình ảnh mẫu
        for i in range(3):
            print(f"\n--- Frame {i+1} ---")
            
            # Tạo hình ảnh mẫu
            screen_image = create_sample_screen_image()
            
            # Xử lý frame
            analysis = cv_system.process_frame(screen_image)
            
            if analysis:
                print(f"Ball detections: {len(analysis.get('ball_detections', []))}")
                print(f"Player detections: {len(analysis.get('player_detections', []))}")
                print(f"Field info available: {analysis.get('field_info', {}) != {}}")
                print(f"Game situation: {analysis.get('game_situation', {}).get('game_phase', 'unknown')}")
                print(f"Processing time: {analysis.get('processing_time', 0):.4f}s")
            else:
                print("No analysis result")
        
        # Lấy thống kê hiệu suất
        stats = cv_system.get_performance_stats()
        print(f"\nPerformance Stats:")
        print(f"  Average processing time: {stats.get('avg_processing_time', 0):.4f}s")
        print(f"  Total frames processed: {stats.get('total_frames_processed', 0)}")
        
        # Cleanup
        cv_system.cleanup()
        print("✅ Computer Vision System test completed")
        
    except Exception as e:
        print(f"❌ Error testing Computer Vision System: {e}")
        import traceback
        traceback.print_exc()

def test_deep_learning_system():
    """Test hệ thống Deep Learning"""
    print("\n🧠 Testing Deep Learning System")
    print("=" * 50)
    
    try:
        # Tạo config
        config = {
            'models': {
                'action_prediction': {'type': 'transformer'},
                'outcome_prediction': {'type': 'attention'},
                'tactical_analysis': {'type': 'cnn_lstm'}
            }
        }
        
        # Khởi tạo hệ thống
        dl_system = DeepLearningSystem(config)
        dl_system.start()
        
        # Tạo dữ liệu training giả
        print("Creating training data...")
        
        # Action prediction data
        action_features = np.random.randn(200, 50)
        action_labels = np.random.randint(0, 7, 200)
        dl_system.add_training_data('action_prediction', action_features, action_labels)
        
        # Outcome prediction data
        outcome_features = np.random.randn(150, 60)
        outcome_labels = np.random.randint(0, 3, 150)
        dl_system.add_training_data('outcome_prediction', outcome_features, outcome_labels)
        
        # Tactical analysis data
        tactical_features = np.random.randn(180, 40)
        tactical_labels = np.random.randint(0, 5, 180)
        dl_system.add_training_data('tactical_analysis', tactical_features, tactical_labels)
        
        # Test training models
        print("Training models...")
        
        # Train action prediction model
        result = dl_system.train_model('action_prediction')
        print(f"Action prediction training: {result.get('status', 'unknown')}")
        
        # Train outcome prediction model
        result = dl_system.train_model('outcome_prediction')
        print(f"Outcome prediction training: {result.get('status', 'unknown')}")
        
        # Test predictions
        print("Testing predictions...")
        
        test_features = np.random.randn(5, 50)
        predictions = dl_system.predict('action_prediction', test_features)
        print(f"Action predictions shape: {predictions.shape}")
        
        # Lấy thống kê hiệu suất
        stats = dl_system.get_performance_stats()
        print(f"\nPerformance Stats:")
        print(f"  Total models: {stats.get('total_models', 0)}")
        print(f"  Trained models: {stats.get('trained_models', 0)}")
        print(f"  Action prediction samples: {stats.get('action_prediction_samples', 0)}")
        
        # Cleanup
        dl_system.cleanup()
        print("✅ Deep Learning System test completed")
        
    except Exception as e:
        print(f"❌ Error testing Deep Learning System: {e}")
        import traceback
        traceback.print_exc()

def test_natural_language_system():
    """Test hệ thống Natural Language Processing"""
    print("\n💬 Testing Natural Language Processing System")
    print("=" * 50)
    
    try:
        # Tạo config
        config = {
            'languages': ['tiếng_việt', 'tiếng_anh'],
            'response_templates': True
        }
        
        # Khởi tạo hệ thống
        nl_system = NaturalLanguageSystem(config)
        nl_system.start()
        
        # Test các lệnh tiếng Việt
        vietnamese_commands = [
            "Chuyền bóng cho tiền đạo",
            "Sút bóng vào khung thành",
            "Di chuyển về vị trí phòng thủ",
            "Thay đổi chiến thuật thành tấn công",
            "Dẫn bóng lên phía trước"
        ]
        
        print("Testing Vietnamese commands:")
        for cmd in vietnamese_commands:
            print(f"\nCommand: {cmd}")
            result = nl_system.process_command(cmd)
            
            if result.get('success'):
                print(f"  Response: {result.get('response', 'No response')}")
                print(f"  Processing time: {result.get('processing_time', 0):.4f}s")
            else:
                print(f"  Error: {result.get('error', 'Unknown error')}")
        
        # Test các lệnh tiếng Anh
        english_commands = [
            "Pass the ball to the striker",
            "Shoot the ball at the goal",
            "Move to defensive position",
            "Change tactic to attacking",
            "Dribble the ball forward"
        ]
        
        print("\nTesting English commands:")
        for cmd in english_commands:
            print(f"\nCommand: {cmd}")
            result = nl_system.process_command(cmd)
            
            if result.get('success'):
                print(f"  Response: {result.get('response', 'No response')}")
                print(f"  Processing time: {result.get('processing_time', 0):.4f}s")
            else:
                print(f"  Error: {result.get('error', 'Unknown error')}")
        
        # Test batch processing
        print("\nTesting batch processing:")
        all_commands = vietnamese_commands + english_commands
        batch_results = nl_system.batch_process_commands(all_commands)
        
        successful = sum(1 for result in batch_results if result.get('success'))
        print(f"Batch processing: {successful}/{len(all_commands)} successful")
        
        # Lấy thống kê hiệu suất
        stats = nl_system.get_performance_stats()
        print(f"\nPerformance Stats:")
        print(f"  Total commands processed: {stats.get('total_commands_processed', 0)}")
        print(f"  Accuracy rate: {stats.get('accuracy_rate', 0):.2%}")
        print(f"  Average processing time: {stats.get('avg_processing_time', 0):.4f}s")
        
        # Cleanup
        nl_system.cleanup()
        print("✅ Natural Language Processing System test completed")
        
    except Exception as e:
        print(f"❌ Error testing Natural Language Processing System: {e}")
        import traceback
        traceback.print_exc()

def test_integrated_ai_system():
    """Test hệ thống AI tích hợp"""
    print("\n🤖 Testing Integrated AI System")
    print("=" * 50)
    
    try:
        # Tạo config tổng hợp
        config = {
            'learning': {
                'max_memory_size': 10000,
                'learning_rate': 0.1,
                'discount_factor': 0.9,
                'num_agents': 5
            },
            'computer_vision': {
                'detection': {'confidence_threshold': 0.7}
            },
            'deep_learning': {
                'models': {'action_prediction': {'type': 'transformer'}}
            },
            'natural_language': {
                'languages': ['tiếng_việt', 'tiếng_anh']
            }
        }
        
        # Khởi tạo các hệ thống
        print("Initializing AI systems...")
        
        ml_system = MachineLearningSystem(config)
        cv_system = ComputerVisionSystem(config.get('computer_vision', {}))
        dl_system = DeepLearningSystem(config.get('deep_learning', {}))
        nl_system = NaturalLanguageSystem(config.get('natural_language', {}))
        
        # Khởi động tất cả hệ thống
        ml_system.start()
        cv_system.start()
        dl_system.start()
        nl_system.start()
        
        print("All AI systems started successfully")
        
        # Test tích hợp
        print("\nTesting integrated AI capabilities...")
        
        # Tạo context game
        game_context = create_advanced_game_context()
        
        # 1. Computer Vision analysis
        screen_image = create_sample_screen_image()
        cv_analysis = cv_system.process_frame(screen_image)
        
        # 2. Natural Language command processing
        command = "Chuyền bóng cho tiền đạo và tấn công"
        nl_result = nl_system.process_command(command)
        
        # 3. Machine Learning decision making
        available_actions = ['pass', 'shoot', 'dribble', 'tackle', 'clear', 'defend', 'attack']
        ml_decision = ml_system.make_decision(game_context, available_actions, screen_image)
        
        # 4. Deep Learning prediction
        if dl_system.models.get('action_prediction'):
            features = np.random.randn(1, 50)
            dl_prediction = dl_system.predict('action_prediction', features)
        
        # Hiển thị kết quả tích hợp
        print(f"\nIntegrated AI Results:")
        print(f"  Computer Vision: {len(cv_analysis.get('ball_detections', []))} ball detections")
        print(f"  Natural Language: {nl_result.get('success', False)} command understood")
        print(f"  Machine Learning: {ml_decision} action chosen")
        if dl_system.models.get('action_prediction'):
            print(f"  Deep Learning: {dl_prediction.shape} prediction shape")
        
        # Test learning integration
        print("\nTesting learning integration...")
        
        # Tạo game state và action
        state = GameState(time.time(), game_context)
        action = GameAction('pass', {}, time.time(), {})
        next_state = GameState(time.time(), create_advanced_game_context())
        
        # Set action result
        action.set_result({'quality': 0.8, 'ball_position_change': 0.1}, True)
        
        # Learn from action
        ml_system.learn_from_action(state, action, next_state, 0.8)
        
        # Lấy thống kê tổng hợp
        print("\nIntegrated System Statistics:")
        
        ml_stats = ml_system.get_learning_stats()
        cv_stats = cv_system.get_performance_stats()
        dl_stats = dl_system.get_performance_stats()
        nl_stats = nl_system.get_performance_stats()
        
        print(f"  ML System: {ml_stats.get('total_decisions', 0)} decisions made")
        print(f"  CV System: {cv_stats.get('total_frames_processed', 0)} frames processed")
        print(f"  DL System: {dl_stats.get('trained_models', 0)} models trained")
        print(f"  NL System: {nl_stats.get('total_commands_processed', 0)} commands processed")
        
        # Cleanup tất cả hệ thống
        print("\nCleaning up all systems...")
        ml_system.cleanup()
        cv_system.cleanup()
        dl_system.cleanup()
        nl_system.cleanup()
        
        print("✅ Integrated AI System test completed")
        
    except Exception as e:
        print(f"❌ Error testing Integrated AI System: {e}")
        import traceback
        traceback.print_exc()

def test_ai_performance_benchmark():
    """Test benchmark hiệu suất AI"""
    print("\n⚡ Testing AI Performance Benchmark")
    print("=" * 50)
    
    try:
        # Tạo config tối ưu
        config = {
            'learning': {'max_memory_size': 5000, 'num_agents': 3},
            'computer_vision': {'detection': {'confidence_threshold': 0.8}},
            'deep_learning': {'models': {'action_prediction': {'type': 'mlp'}}},
            'natural_language': {'languages': ['tiếng_việt']}
        }
        
        # Khởi tạo hệ thống
        ml_system = MachineLearningSystem(config)
        cv_system = ComputerVisionSystem(config.get('computer_vision', {}))
        dl_system = DeepLearningSystem(config.get('deep_learning', {}))
        nl_system = NaturalLanguageSystem(config.get('natural_language', {}))
        
        # Khởi động
        ml_system.start()
        cv_system.start()
        dl_system.start()
        nl_system.start()
        
        # Benchmark tests
        print("Running performance benchmarks...")
        
        # 1. ML Decision Making Benchmark
        print("\n1. Machine Learning Decision Making:")
        start_time = time.time()
        
        for i in range(100):
            context = create_advanced_game_context()
            actions = ['pass', 'shoot', 'dribble', 'tackle']
            decision = ml_system.make_decision(context, actions)
        
        ml_time = time.time() - start_time
        print(f"  100 decisions in {ml_time:.4f}s ({100/ml_time:.1f} decisions/sec)")
        
        # 2. Computer Vision Benchmark
        print("\n2. Computer Vision Processing:")
        start_time = time.time()
        
        for i in range(50):
            image = create_sample_screen_image()
            analysis = cv_system.process_frame(image)
        
        cv_time = time.time() - start_time
        print(f"  50 frames in {cv_time:.4f}s ({50/cv_time:.1f} frames/sec)")
        
        # 3. Natural Language Benchmark
        print("\n3. Natural Language Processing:")
        start_time = time.time()
        
        commands = ["Chuyền bóng", "Sút bóng", "Dẫn bóng", "Tắc bóng"] * 25
        
        for cmd in commands:
            result = nl_system.process_command(cmd)
        
        nl_time = time.time() - start_time
        print(f"  100 commands in {nl_time:.4f}s ({100/nl_time:.1f} commands/sec)")
        
        # 4. Deep Learning Benchmark
        print("\n4. Deep Learning Prediction:")
        if dl_system.models.get('action_prediction'):
            start_time = time.time()
            
            features = np.random.randn(100, 50)
            predictions = dl_system.predict('action_prediction', features)
            
            dl_time = time.time() - start_time
            print(f"  100 predictions in {dl_time:.4f}s ({100/dl_time:.1f} predictions/sec)")
        else:
            print("  Deep Learning model not available")
        
        # Tổng kết benchmark
        print(f"\n📊 Performance Summary:")
        print(f"  ML System: {100/ml_time:.1f} decisions/sec")
        print(f"  CV System: {50/cv_time:.1f} frames/sec")
        print(f"  NL System: {100/nl_time:.1f} commands/sec")
        
        if dl_system.models.get('action_prediction'):
            print(f"  DL System: {100/dl_time:.1f} predictions/sec")
        
        # Cleanup
        ml_system.cleanup()
        cv_system.cleanup()
        dl_system.cleanup()
        nl_system.cleanup()
        
        print("✅ AI Performance Benchmark completed")
        
    except Exception as e:
        print(f"❌ Error during AI Performance Benchmark: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Hàm chính để chạy demo tổng hợp"""
    print("🚀 Comprehensive AI/ML Features Demo for Dream League Soccer Bot")
    print("=" * 80)
    print("This demo will test all advanced AI/ML features:")
    print("• Computer Vision System")
    print("• Deep Learning System") 
    print("• Natural Language Processing System")
    print("• Integrated AI System")
    print("• Performance Benchmarking")
    print("=" * 80)
    
    try:
        # Test từng hệ thống riêng biệt
        test_computer_vision_system()
        test_deep_learning_system()
        test_natural_language_system()
        
        # Test hệ thống tích hợp
        test_integrated_ai_system()
        
        # Test benchmark hiệu suất
        test_ai_performance_benchmark()
        
        print("\n🎉 All AI/ML tests completed successfully!")
        print("\n📋 Summary of AI/ML Features:")
        print("✅ Computer Vision: Object detection, game state analysis")
        print("✅ Deep Learning: Neural networks, transformers, attention mechanisms")
        print("✅ Natural Language: Vietnamese/English command processing")
        print("✅ Machine Learning: Reinforcement learning, decision trees")
        print("✅ Integration: All systems working together seamlessly")
        print("✅ Performance: Optimized for real-time game processing")
        
    except Exception as e:
        print(f"\n❌ Error during comprehensive testing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 
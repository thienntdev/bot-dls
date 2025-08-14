#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Demo file để test các tính năng AI/ML nâng cao
"""

import time
import numpy as np
import random
from typing import Dict, Any, List
import json

from machine_learning import (
    MachineLearningSystem, 
    GameState, 
    GameAction,
    AdvancedFeatureEngineer,
    NeuralNetworkPredictor,
    MultiAgentLearner,
    PerformanceOptimizer
)

def create_sample_game_context() -> Dict[str, Any]:
    """Tạo context game mẫu để test"""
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
        'possession_duration': random.randint(0, 120)
    }

def create_sample_screen_image() -> np.ndarray:
    """Tạo hình ảnh màn hình mẫu để test"""
    # Tạo hình ảnh giả với kích thước 1920x1080
    height, width = 1080, 1920
    
    # Tạo background xanh lá (sân bóng)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = 50   # Blue channel
    image[:, :, 1] = 150  # Green channel  
    image[:, :, 2] = 50   # Red channel
    
    # Thêm một số đối tượng trắng (bóng, cầu thủ)
    try:
        import cv2
        # Bóng
        ball_center = (random.randint(100, width-100), random.randint(100, height-100))
        cv2.circle(image, ball_center, 20, (255, 255, 255), -1)
        
        # Cầu thủ
        player_center = (random.randint(100, width-100), random.randint(100, height-100))
        cv2.circle(image, player_center, 30, (255, 255, 255), -1)
    except ImportError:
        # Fallback: tạo hình tròn đơn giản bằng numpy
        ball_center = (random.randint(100, width-100), random.randint(100, height-100))
        y, x = np.ogrid[:height, :width]
        ball_mask = (x - ball_center[0])**2 + (y - ball_center[1])**2 <= 20**2
        image[ball_mask] = [255, 255, 255]
        
        player_center = (random.randint(100, width-100), random.randint(100, height-100))
        player_mask = (x - player_center[0])**2 + (y - player_center[1])**2 <= 30**2
        image[player_mask] = [255, 255, 255]
    
    return image

def test_feature_engineering():
    """Test tính năng trích xuất đặc trưng nâng cao"""
    print("=== Testing Advanced Feature Engineering ===")
    
    feature_engineer = AdvancedFeatureEngineer()
    
    # Test với context đơn giản
    context = create_sample_game_context()
    features = feature_engineer.extract_advanced_features(context)
    
    print(f"Extracted {len(features)} features:")
    for name, value in list(features.items())[:10]:  # Show first 10
        print(f"  {name}: {value:.4f}")
    
    # Test với hình ảnh
    try:
        import cv2
        screen_image = create_sample_screen_image()
        features_with_image = feature_engineer.extract_advanced_features(context, screen_image)
        
        print(f"\nWith image processing: {len(features_with_image)} features")
        for name, value in list(features_with_image.items())[-5:]:  # Show last 5 (image features)
            print(f"  {name}: {value:.4f}")
            
    except ImportError:
        print("OpenCV not available, skipping image feature test")
    
    print()

def test_neural_network():
    """Test neural network predictor"""
    print("=== Testing Neural Network Predictor ===")
    
    # Tạo neural network với 20 input features
    nn = NeuralNetworkPredictor(input_size=20, hidden_size=32)
    
    # Tạo dữ liệu training giả
    X = np.random.randn(100, 20)
    y = np.random.randn(100)
    
    print(f"Training neural network with {len(X)} samples...")
    start_time = time.time()
    nn.train(X, y, epochs=50)
    training_time = time.time() - start_time
    
    print(f"Training completed in {training_time:.2f} seconds")
    print(f"Neural network trained: {nn.is_trained}")
    
    # Test prediction
    test_X = np.random.randn(5, 20)
    predictions = nn.predict(test_X)
    
    print(f"Predictions shape: {predictions.shape}")
    print(f"Sample predictions: {predictions.flatten()[:3]}")
    print()

def test_multi_agent_learning():
    """Test multi-agent learning system"""
    print("=== Testing Multi-Agent Learning ===")
    
    multi_agent = MultiAgentLearner(num_agents=5)
    
    print(f"Created {len(multi_agent.agents)} agents")
    
    # Test agent selection
    contexts = [
        {'score_difference': -2, 'time_remaining': 20, 'possession': 0.3},  # Need comeback
        {'score_difference': 2, 'time_remaining': 15, 'possession': 0.7},   # Need defense
        {'score_difference': 0, 'time_remaining': 45, 'possession': 0.4}    # Normal play
    ]
    
    for i, context in enumerate(contexts):
        selected_agent = multi_agent.select_agent(context)
        print(f"Context {i+1}: Selected agent {selected_agent}")
    
    # Test performance update
    game_result = {
        'final_score_difference': 1,
        'final_possession': 0.6,
        'goals_scored': 2,
        'goals_conceded': 1
    }
    
    multi_agent.update_agent_performance(0, game_result)
    print(f"Agent 0 performance: {multi_agent.agents[0]['performance']:.3f}")
    
    # Test strategy evolution
    print("Evolving strategies...")
    multi_agent.evolve_strategies()
    print(f"Strategies evolved. Best agent: {multi_agent.best_agent}")
    print()

def test_performance_optimization():
    """Test performance optimization system"""
    print("=== Testing Performance Optimization ===")
    
    optimizer = PerformanceOptimizer()
    
    # Record some sample metrics
    metrics = [
        ('decision_accuracy', 0.75),
        ('response_time', 0.08),
        ('memory_usage', 0.6),
        ('decision_accuracy', 0.78),
        ('response_time', 0.07),
        ('memory_usage', 0.65),
        ('decision_accuracy', 0.82),
        ('response_time', 0.06),
        ('memory_usage', 0.7)
    ]
    
    for metric_name, value in metrics:
        optimizer.record_metric(metric_name, value)
    
    # Analyze performance
    analysis = optimizer.analyze_performance()
    
    print("Performance Analysis:")
    for metric_name, data in analysis.items():
        if metric_name != 'system_health':
            print(f"  {metric_name}:")
            print(f"    Mean: {data['mean']:.3f}")
            print(f"    Trend: {data['trend']}")
            print(f"    Recommendation: {data['recommendation']}")
    
    print(f"System Health: {analysis.get('system_health', 'unknown')}")
    print()

def test_full_ml_system():
    """Test toàn bộ hệ thống ML"""
    print("=== Testing Full ML System ===")
    
    # Tạo config
    config = {
        'learning': {
            'max_memory_size': 5000,
            'learning_rate': 0.1,
            'discount_factor': 0.9,
            'num_agents': 3
        }
    }
    
    # Khởi tạo hệ thống
    ml_system = MachineLearningSystem(config)
    
    print("Starting ML system...")
    ml_system.start()
    
    # Test decision making
    available_actions = ['pass', 'shoot', 'dribble', 'tackle', 'clear']
    
    print("\nTesting decision making:")
    for i in range(5):
        context = create_sample_game_context()
        decision = ml_system.make_decision(context, available_actions)
        print(f"  Decision {i+1}: {decision}")
    
    # Test learning
    print("\nTesting learning system:")
    for i in range(3):
        state = GameState(time.time(), create_sample_game_context())
        action = GameAction('pass', {}, time.time(), {})
        next_state = GameState(time.time(), create_sample_game_context())
        
        # Set action result
        action.set_result({'quality': 0.8, 'ball_position_change': 0.1}, True)
        
        # Learn from action
        ml_system.learn_from_action(state, action, next_state, 0.8)
        print(f"  Learned from action {i+1}")
    
    # Get statistics
    stats = ml_system.get_learning_stats()
    print(f"\nLearning Statistics:")
    print(f"  Total decisions: {stats['total_decisions']}")
    print(f"  Successful decisions: {stats['successful_decisions']}")
    print(f"  Decision success rate: {stats['decision_success_rate']:.3f}")
    print(f"  Neural network available: {stats['neural_network_available']}")
    print(f"  Best agent: {stats['best_agent']}")
    
    # Cleanup
    ml_system.cleanup()
    print("\nML system cleaned up")

def main():
    """Hàm chính để chạy demo"""
    print("🚀 AI/ML Features Demo for Dream League Soccer Bot")
    print("=" * 60)
    
    try:
        # Test từng component
        test_feature_engineering()
        test_neural_network()
        test_multi_agent_learning()
        test_performance_optimization()
        
        # Test toàn bộ hệ thống
        test_full_ml_system()
        
        print("✅ All tests completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 
#!/usr/bin/env python3
"""
Test script to verify TaylorSeer forecasting implementation.
"""
import torch
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dllm_cache.cache import dLLMCache, dLLMCacheConfig
from dataclasses import asdict

def test_taylorseer_basic():
    """Test basic TaylorSeer forecasting functionality."""
    print("=== Testing TaylorSeer Basic Functionality ===")
    
    # Test with order 1
    cache_config = dLLMCacheConfig(taylorseer_order=1)
    cache = dLLMCache.new_instance(**asdict(cache_config))
    cache.reset_cache()
    
    # Simulate some hidden states (B=1, seq=4, dim=512)
    x1 = torch.randn(1, 4, 512)
    x2 = torch.randn(1, 4, 512) 
    x3 = torch.randn(1, 4, 512)
    
    print(f"TaylorSeer order: {cache.taylorseer_order}")
    
    # Push states to history
    cache.push_ts_state(0, x1, "test")
    forecast_1 = cache.forecast_next(0, "test")
    print(f"Forecast after 1 state: {forecast_1 is not None}")
    
    cache.push_ts_state(0, x2, "test")
    forecast_2 = cache.forecast_next(0, "test")
    print(f"Forecast after 2 states: {forecast_2 is not None}")
    if forecast_2 is not None:
        print(f"Forecast shape: {forecast_2.shape}")
        # First order: x3_pred = x2 + (x2 - x1)
        expected = x2 + (x2 - x1)
        print(f"First order forecast matches expected: {torch.allclose(forecast_2, expected, atol=1e-6)}")
    
    cache.push_ts_state(0, x3, "test")
    forecast_3 = cache.forecast_next(0, "test")
    print(f"Forecast after 3 states: {forecast_3 is not None}")
    
    print()

def test_taylorseer_order2():
    """Test second-order TaylorSeer forecasting."""
    print("=== Testing TaylorSeer Second Order ===")
    
    # Test with order 2
    cache_config = dLLMCacheConfig(taylorseer_order=2)
    cache = dLLMCache.new_instance(**asdict(cache_config))
    cache.reset_cache()
    
    # Simulate sequential hidden states with pattern
    x1 = torch.ones(1, 2, 64) * 1.0
    x2 = torch.ones(1, 2, 64) * 2.0  
    x3 = torch.ones(1, 2, 64) * 4.0  # quadratic growth pattern
    
    print(f"TaylorSeer order: {cache.taylorseer_order}")
    
    cache.push_ts_state(0, x1, "test")
    cache.push_ts_state(0, x2, "test") 
    cache.push_ts_state(0, x3, "test")
    
    forecast = cache.forecast_next(0, "test")
    print(f"Second order forecast available: {forecast is not None}")
    if forecast is not None:
        print(f"Forecast shape: {forecast.shape}")
        # Second order: x4_pred = x3 + (x3-x2) + 0.5*((x3-x2)-(x2-x1))
        d1 = x3 - x2  # 2.0
        d2 = x2 - x1  # 1.0
        expected = x3 + d1 + 0.5 * (d1 - d2)  # 4 + 2 + 0.5*(2-1) = 6.5
        print(f"Expected next value: {expected[0,0,0].item():.2f}")
        print(f"Forecasted value: {forecast[0,0,0].item():.2f}")
    
    print()

def test_disabled_taylorseer():
    """Test that TaylorSeer is disabled when order=0."""
    print("=== Testing Disabled TaylorSeer ===")
    
    cache_config = dLLMCacheConfig(taylorseer_order=0)
    cache = dLLMCache.new_instance(**asdict(cache_config))
    cache.reset_cache()
    
    x1 = torch.randn(1, 4, 512)
    x2 = torch.randn(1, 4, 512)
    
    cache.push_ts_state(0, x1, "test")
    cache.push_ts_state(0, x2, "test")
    
    forecast = cache.forecast_next(0, "test")
    print(f"Forecast when disabled (order=0): {forecast is not None}")
    print()

if __name__ == "__main__":
    test_disabled_taylorseer()
    test_taylorseer_basic()
    test_taylorseer_order2()
    print("✅ TaylorSeer tests completed!")

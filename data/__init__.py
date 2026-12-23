"""Synthetic customer-product interaction generation."""

from .generate_data import CATEGORIES, generate_events, generate_products, generate_users

__all__ = ["CATEGORIES", "generate_events", "generate_products", "generate_users"]

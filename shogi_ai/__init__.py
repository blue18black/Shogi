"""将棋 AI（dlshogi 方式: 棋譜で事前学習 → 自己対局で強化）。"""
from .board import DEFAULT_MAX_PLIES, Game, Result, perft
from .moves import N_ACTIONS, legal_moves_and_labels, move_label

__all__ = ["DEFAULT_MAX_PLIES", "Game", "Result", "perft", "N_ACTIONS", "legal_moves_and_labels", "move_label"]

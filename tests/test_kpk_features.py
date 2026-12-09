"""KPK feature extraction returns every feature, zeros included."""

import chess
import pytest

from endgame.features.kpk_geom import extract_kpk_features


def test_black_to_move_has_turn_zero():
    feats = extract_kpk_features(chess.Board("8/4k3/8/4K3/4P3/8/8/8 b - - 0 1"))
    assert feats["turn"] == 0


def test_every_position_has_the_same_features():
    a = extract_kpk_features(chess.Board("8/4k3/8/4K3/4P3/8/8/8 b - - 0 1"))
    b = extract_kpk_features(chess.Board("k7/8/8/8/8/8/P7/7K w - - 0 1"))
    assert a.keys() == b.keys()
    assert a["pawn_file"] == 4 and b["pawn_file"] == 0  # a-file is 0, not missing
    assert a["wk_bk_df"] == 0  # kings on the same file


def kings(wk, bk):
    board = chess.Board(None)
    board.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
    pawn = next(sq for sq in (chess.A2, chess.B2, chess.C2) if sq not in (wk, bk))
    board.set_piece_at(pawn, chess.Piece(chess.PAWN, chess.WHITE))
    return extract_kpk_features(board)


@pytest.mark.parametrize("wk, bk, feature, expected", [
    ("e4", "e6", "rank_opposition_parity", 1),  # direct
    ("e2", "e6", "rank_opposition_parity", 1),  # distant
    ("e3", "e6", "rank_opposition_parity", 0),  # two squares between
    ("c4", "e4", "file_opposition_parity", 1),
    ("c4", "g4", "file_opposition_parity", 1),
    ("c4", "f4", "file_opposition_parity", 0),
    ("d4", "f6", "diagonal_opposition", 1),
    ("d4", "g7", "diagonal_opposition", 0),
])
def test_opposition_examples(wk, bk, feature, expected):
    assert kings(chess.parse_square(wk), chess.parse_square(bk))[feature] == expected


def test_opposition_means_an_odd_number_of_squares_between():
    # Counts the squares between the kings with python-chess instead of using gaps.
    for wk in chess.SQUARES:
        for bk in chess.SQUARES:
            if chess.square_distance(wk, bk) < 2:
                continue
            odd = len(chess.SquareSet.between(wk, bk)) % 2 == 1
            same_file = chess.square_file(wk) == chess.square_file(bk)
            same_rank = chess.square_rank(wk) == chess.square_rank(bk)
            feats = kings(wk, bk)
            assert feats["rank_opposition_parity"] == int(odd and same_file)
            assert feats["file_opposition_parity"] == int(odd and same_rank)
            assert feats["diagonal_opposition"] == int(odd and not same_file and not same_rank)

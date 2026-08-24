import chess
import numpy as np
import gymnasium as gym
from gymnasium import spaces


def board_to_array(board):
    arr = np.zeros((8, 8), dtype=np.int8)

    values = {
        chess.PAWN: 1,
        chess.KNIGHT: 2,
        chess.BISHOP: 3,
        chess.ROOK: 4,
        chess.QUEEN: 5,
        chess.KING: 6
    }

    for square in chess.SQUARES:
        piece = board.piece_at(square)

        if piece:
            value = values[piece.piece_type]

            if piece.color == chess.BLACK:
                value *= -1

            row = 7 - chess.square_rank(square)
            col = chess.square_file(square)

            arr[row][col] = value

    return arr


PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9
}


class ChessEnv(gym.Env):

    def __init__(self):
        super().__init__()

        self.board = chess.Board()

        
        self.max_moves = 100

        self.move_count = 0

        self.observation_space = spaces.Box(
            low=-6,
            high=6,
            shape=(8, 8),
            dtype=np.int8
        )

        self.action_space = spaces.Discrete(4096)

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.board.reset()
        self.move_count = 0

        return board_to_array(self.board), {}

    def get_action_mask(self):

        mask = np.zeros(4096, dtype=np.int8)

        for move in self.board.legal_moves:
            action = move.from_square * 64 + move.to_square
            mask[action] = 1

        return mask

    def step(self, action):

        reward = 0

        from_square = action // 64
        to_square = action % 64

        move = chess.Move(from_square, to_square)

        piece = self.board.piece_at(from_square)

        if piece and piece.piece_type == chess.PAWN:

            rank = chess.square_rank(to_square)

            if rank == 0 or rank == 7:
                move = chess.Move(
                    from_square,
                    to_square,
                    promotion=chess.QUEEN
                )
        legal_moves = list(self.board.legal_moves)

        if move not in legal_moves:

            return (
                board_to_array(self.board),
                -5,
                False,
                False,
                {}
            )
        captured_piece = self.board.piece_at(to_square)

        self.board.push(move)

        if captured_piece:
            reward += PIECE_VALUES.get(
                captured_piece.piece_type,
                0
            )

        if move.promotion == chess.QUEEN:
            reward += 20

        if self.board.is_check():
            reward += 2

        reward += (
            30 - len(list(self.board.legal_moves))
        ) * 0.05

        if self.board.is_repetition(2):
            reward -= 1
        if self.board.is_checkmate():
            return (
                board_to_array(self.board),
                reward + 300,
                True,
                False,
                {}
            )

        if self.board.is_stalemate():
            return (
                board_to_array(self.board),
                reward - 20,
                True,
                False,
                {}
            )

        if (
            self.board.is_insufficient_material()
            or self.board.is_fifty_moves()
            or self.board.is_repetition()
        ):
            return (
                board_to_array(self.board),
                reward - 10,
                True,
                False,
                {}
            )
        opp_moves = list(self.board.legal_moves)

        if opp_moves:

            opp_move = np.random.choice(opp_moves)

            opp_captured_piece = self.board.piece_at(
                opp_move.to_square
            )

            self.board.push(opp_move)
            if opp_captured_piece:
                reward -= PIECE_VALUES.get(
                    opp_captured_piece.piece_type,
                    0
                )
            if self.board.is_checkmate():
                return (
                    board_to_array(self.board),
                    reward - 300,
                    True,
                    False,
                    {}
                )
            if self.board.is_stalemate():
                return (
                    board_to_array(self.board),
                    reward - 20,
                    True,
                    False,
                    {}
                )

            if (
                self.board.is_insufficient_material()
                or self.board.is_fifty_moves()
                or self.board.is_repetition()
            ):
                return (
                    board_to_array(self.board),
                    reward - 10,
                    True,
                    False,
                    {}
                )

        self.move_count += 1

        if self.move_count >= self.max_moves:

            return (
                board_to_array(self.board),
                reward - 50,
                False,
                True,
                {}
            )
        reward -= 0.05

        return (
            board_to_array(self.board),
            reward,
            False,
            False,
            {}
        )
import pygame
import chess
import numpy as np

from sb3_contrib import MaskablePPO

# ==================================================
# PYGAME
# ==================================================

pygame.init()

WIDTH = 640
HEIGHT = 640
SQ_SIZE = WIDTH // 8

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("RL Chess")

LIGHT = (240, 217, 181)
DARK = (181, 136, 99)

# ==================================================
# MODEL
# ==================================================

model = MaskablePPO.load("chess_masked_reward_v4")

# ==================================================
# BOARD
# ==================================================

board = chess.Board()

selected_square = None

running = True

# ==================================================
# LOAD PIECES
# ==================================================

pieces = {}

piece_files = {
    'P': 'white-pawn.png',
    'N': 'white-knight.png',
    'B': 'white-bishop.png',
    'R': 'white-rook.png',
    'Q': 'white-queen.png',
    'K': 'white-king.png',

    'p': 'black-pawn.png',
    'n': 'black-knight.png',
    'b': 'black-bishop.png',
    'r': 'black-rook.png',
    'q': 'black-queen.png',
    'k': 'black-king.png',
}

for symbol, filename in piece_files.items():

    image = pygame.image.load(
        f"pieces/{filename}"
    )

    image = pygame.transform.scale(
        image,
        (SQ_SIZE, SQ_SIZE)
    )

    pieces[symbol] = image

# ==================================================
# OBSERVATION
# ==================================================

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

# ==================================================
# ACTION MASK
# ==================================================

def get_action_mask(board):

    mask = np.zeros(4096, dtype=np.int8)

    for move in board.legal_moves:

        action = move.from_square * 64 + move.to_square

        mask[action] = 1

    return mask

# ==================================================
# DRAW BOARD
# ==================================================

def draw_board():

    for row in range(8):
        for col in range(8):

            color = LIGHT if (row + col) % 2 == 0 else DARK

            pygame.draw.rect(
                screen,
                color,
                (
                    col * SQ_SIZE,
                    row * SQ_SIZE,
                    SQ_SIZE,
                    SQ_SIZE
                )
            )

    if selected_square is not None:

        row = 7 - chess.square_rank(selected_square)
        col = chess.square_file(selected_square)

        pygame.draw.rect(
            screen,
            (255, 255, 0),
            (
                col * SQ_SIZE,
                row * SQ_SIZE,
                SQ_SIZE,
                SQ_SIZE
            ),
            4
        )

# ==================================================
# DRAW PIECES
# ==================================================

def draw_pieces():

    for square in chess.SQUARES:

        piece = board.piece_at(square)

        if piece:

            row = 7 - chess.square_rank(square)
            col = chess.square_file(square)

            screen.blit(
                pieces[piece.symbol()],
                (
                    col * SQ_SIZE,
                    row * SQ_SIZE
                )
            )

# ==================================================
# MOUSE TO SQUARE
# ==================================================

def square_from_mouse(pos):

    x, y = pos

    col = x // SQ_SIZE
    row = y // SQ_SIZE

    return chess.square(
        col,
        7 - row
    )

# ==================================================
# GAME END CHECK
# ==================================================

def check_game_end():

    global running

    if board.is_check():
        print("\nCHECK!")

    if board.is_checkmate():

        if board.turn == chess.WHITE:
            print("\nBLACK WINS BY CHECKMATE")
        else:
            print("\nWHITE WINS BY CHECKMATE")

        running = False

    elif board.is_stalemate():

        print("\nSTALEMATE")
        running = False

    elif board.is_insufficient_material():

        print("\nDRAW - INSUFFICIENT MATERIAL")
        running = False

# ==================================================
# AI MOVE
# ==================================================

def ai_move():

    if board.is_game_over():
        return

    obs = board_to_array(board)

    mask = get_action_mask(board)

    action, _ = model.predict(
        obs,
        action_masks=mask,
        deterministic=True
    )

    from_sq = action // 64
    to_sq = action % 64

    move = chess.Move(
        from_sq,
        to_sq
    )

    piece = board.piece_at(from_sq)

    if piece and piece.piece_type == chess.PAWN:

        rank = chess.square_rank(to_sq)

        if rank == 0 or rank == 7:

            move = chess.Move(
                from_sq,
                to_sq,
                promotion=chess.QUEEN
            )

    if move in board.legal_moves:

        board.push(move)

        print("AI:", move)

        check_game_end()

# ==================================================
# MAIN LOOP
# ==================================================

while running:

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.MOUSEBUTTONDOWN:

            # Human always White
            if board.turn != chess.WHITE:
                continue

            square = square_from_mouse(
                pygame.mouse.get_pos()
            )

            # First Click
            if selected_square is None:

                piece = board.piece_at(square)

                if (
                    piece
                    and piece.color == chess.WHITE
                ):
                    selected_square = square

            # Second Click
            else:

                move = chess.Move(
                    selected_square,
                    square
                )

                piece = board.piece_at(
                    selected_square
                )

                # Promotion
                if (
                    piece
                    and piece.piece_type == chess.PAWN
                ):

                    rank = chess.square_rank(square)

                    if rank == 0 or rank == 7:

                        move = chess.Move(
                            selected_square,
                            square,
                            promotion=chess.QUEEN
                        )

                if move in board.legal_moves:

                    board.push(move)

                    print("Human:", move)

                    check_game_end()

                    if (
                        running
                        and board.turn == chess.BLACK
                    ):
                        ai_move()

                selected_square = None

    draw_board()
    draw_pieces()

    pygame.display.flip()

pygame.quit()
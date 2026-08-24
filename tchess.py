import chess

board = chess.Board()

print(board)

print("\nLegal moves:")

for move in board.legal_moves:
    print(move)
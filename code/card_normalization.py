def find_card(frame):
    ...

def order_corners(p):
    ...

#Input: raw camera frame. Output: 488×680 BGR image, same geometry as the Scryfall normal images in your D

# def normalize(frame, quad=None):
#     if quad is None:
#         quad = find_card(frame)
#     if quad is None:
#         return None
#     card = warp(frame, quad)
#     if not warp_is_valid(card):
#         return None
#     return normalize_lighting(card)
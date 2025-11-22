import numpy as np

# Hand landmark indices
WRIST = 0
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
RING_MCP = 13
PINKY_MCP = 17
PINKY_TIP = 20

NUM_LM = 21
NUM_COORD = 2


def normalize_landmarks(flat):
    pts = flat.reshape(NUM_LM, NUM_COORD).astype(np.float32)

    wrist = pts[0]
    pts = pts - wrist

    max_val = np.max(np.abs(pts))
    if max_val > 0:
        pts = pts / max_val

    return pts.astype(np.float32)


def unit(v):
    n = np.linalg.norm(v) + 1e-8
    return v / n


def angle(u, v):
    u = unit(u)
    v = unit(v)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    return np.arccos(dot)


def extract_synthetic(pts):
    wrist = pts[WRIST]
    idx_mcp = pts[INDEX_MCP]
    pinky_mcp = pts[PINKY_MCP]

    thumb_vec = unit(pts[THUMB_TIP] - pts[THUMB_MCP])
    base_vec = unit(idx_mcp - wrist)

    thumb_angle = angle(thumb_vec, base_vec)

    idx_vec = unit(pts[INDEX_TIP] - pts[INDEX_MCP])
    mid_vec = unit(pts[12] - pts[MIDDLE_MCP])
    ring_vec = unit(pts[16] - pts[RING_MCP])
    pinky_vec = unit(pts[PINKY_TIP] - pts[PINKY_MCP])

    angles = [
        angle(idx_vec, base_vec),
        angle(mid_vec, base_vec),
        angle(ring_vec, base_vec),
        angle(pinky_vec, base_vec),
    ]

    thumb_idx_dist = np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_TIP])

    def curl(mcp, pip, tip):
        m = pts[mcp]
        p = pts[pip]
        t = pts[tip]
        return float((np.linalg.norm(t - p)) / (np.linalg.norm(t - m) + 1e-8))

    curls = [
        curl(THUMB_MCP, THUMB_IP, THUMB_TIP),
        curl(INDEX_MCP, INDEX_PIP, INDEX_TIP),
        curl(MIDDLE_MCP, 10, 12),
        curl(RING_MCP, 14, 16),
        curl(PINKY_MCP, 18, PINKY_TIP),
    ]

    return np.array(
        [thumb_angle] + angles + [thumb_idx_dist] + curls,
        dtype=np.float32
    )


def extract_features_from_flat(flat):
    norm = normalize_landmarks(flat).flatten()
    pts = norm.reshape(NUM_LM, NUM_COORD)
    synth = extract_synthetic(pts)
    return np.concatenate([norm, synth], axis=0).astype(np.float32)

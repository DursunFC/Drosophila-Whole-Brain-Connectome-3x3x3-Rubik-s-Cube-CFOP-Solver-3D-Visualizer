import os
import re
import json
import time
import heapq
import base64
import threading
import traceback
import webbrowser
import warnings
from http.server import HTTPServer, BaseHTTPRequestHandler

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import eigs
import torch
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, r2_score
import xgboost as xgb
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=UserWarning)
torch.sparse.check_sparse_tensor_invariants.disable()

t_total_start = time.perf_counter()

# ==========================================
# 0. Hiperparametreler, Kayıt ve Sunucu Ayarları
# ==========================================
SAVE_DIR           = "cfop_drosophila_models_v2"
MIN_SYNAPSE_WEIGHT = 5
READOUT_DIM        = 512
RESERVOIR_STEPS    = 3
BATCH_SIZE_GPU     = 3072
INPUT_DIM          = 288
TEST_SEED          = 12345

PORT               = 8765
VIS_NEURON_TARGET  = 3800
VIS_EDGE_TARGET    = 1600

STAGE_DISPLAY_NAMES = [
    "Beyaz Artı (Cross)",
    "F2L-1 (Ön-Sağ)",
    "F2L-2 (Ön-Sol)",
    "F2L-3 (Arka-Sağ)",
    "F2L-4 (Arka-Sol)",
    "Son Katman (OLL+PLL)",
]

REGION_DEFS = [
    {"id": 0, "key": "optic",   "name": "Optik Lob (LC/VPN)",         "color": "#00e5ff", "anchor": [ 2.35,  0.15,  0.25]},
    {"id": 1, "key": "antenn",  "name": "Anten Lobu (PN/ORN)",        "color": "#3b82f6", "anchor": [-1.15, -1.05,  1.55]},
    {"id": 2, "key": "mb",      "name": "Mantar Cisimciği (KC/MBON)", "color": "#e879f9", "anchor": [ 0.45,  1.55,  0.55]},
    {"id": 3, "key": "cx",      "name": "Merkezi Kompleks (PFL/EPG)", "color": "#f59e0b", "anchor": [-0.55,  0.35, -0.35]},
    {"id": 4, "key": "motor",   "name": "Motor Çıkış (DN)",           "color": "#10b981", "anchor": [-0.45, -1.85, -1.25]},
    {"id": 5, "key": "inter",   "name": "Ara Nöronlar (Protokorteks)","color": "#64748b", "anchor": [ 0.10, -0.10, -0.15]},
]

use_gpu = torch.cuda.is_available()
device = torch.device("cuda" if use_gpu else "cpu")
print(f"Drosophila Tam Beyin CFOP v4 (En İyi Model + Kesintisiz 3D Sunucu) | GPU: {torch.cuda.get_device_name(0) if use_gpu else 'Yok (CPU)'}")

# ==========================================
# 1. Tam Beyin Konnektomunu Yükleme (GPU-CSR)
# ==========================================
t_load_start = time.perf_counter()
edges = pd.read_csv(
    "traced-total-connections.csv",
    usecols=["bodyId_pre", "bodyId_post", "weight"]
)
edges = edges[edges["weight"] >= MIN_SYNAPSE_WEIGHT]

unique_nodes = np.union1d(edges["bodyId_pre"].values, edges["bodyId_post"].values)
n_nodes = len(unique_nodes)
node_to_idx = pd.Series(np.arange(n_nodes, dtype=np.int64), index=unique_nodes)

src_idx = node_to_idx.loc[edges["bodyId_pre"].values].values
dst_idx = node_to_idx.loc[edges["bodyId_post"].values].values
raw_weights = edges["weight"].values.astype(np.float32)
weights = np.log1p(raw_weights)

W_csr = sp.csr_array((weights, (dst_idx, src_idx)), shape=(n_nodes, n_nodes), dtype=np.float32)

try:
    eigvals = eigs(W_csr, k=1, which="LM", return_eigenvectors=False, maxiter=500)
    spectral_radius = float(np.abs(eigvals[0]))
except Exception:
    v = np.random.default_rng(42).standard_normal(n_nodes).astype(np.float32)
    v /= np.linalg.norm(v)
    for _ in range(30):
        v = W_csr @ v
        spectral_radius = float(np.linalg.norm(v))
        v /= spectral_radius

W_csr.data *= (0.95 / spectral_radius)

header_cols = list(pd.read_csv("traced-neurons.csv", nrows=0).columns)
use_cols = [c for c in ("bodyId", "type", "somaLocation") if c in header_cols]
neurons = pd.read_csv("traced-neurons.csv", usecols=use_cols)
neurons["type"] = neurons["type"].fillna("Unknown").astype(str)
sub_neurons = neurons[neurons["bodyId"].isin(unique_nodes)].copy()
sub_neurons["idx"] = sub_neurons["bodyId"].map(node_to_idx)

idx_to_body = np.zeros(n_nodes, dtype=np.int64)
idx_to_type = np.full(n_nodes, "Unknown", dtype=object)
idx_to_body[sub_neurons["idx"].values] = sub_neurons["bodyId"].values
idx_to_type[sub_neurons["idx"].values] = sub_neurons["type"].values

degrees = np.bincount(src_idx, minlength=n_nodes) + np.bincount(dst_idx, minlength=n_nodes)

in_mask = sub_neurons["type"].str.contains(r"PN|ORN|^LC|^LPLC|VPN", case=False, regex=True)
input_idx_cpu = np.sort(sub_neurons.loc[in_mask, "idx"].unique().astype(np.int64))

out_mask = sub_neurons["type"].str.contains(r"^DN|^MBON|^PFL", case=False, regex=True)
bio_out_idx = sub_neurons.loc[out_mask, "idx"].unique().astype(np.int64)

bio_out_sorted = bio_out_idx[np.argsort(degrees[bio_out_idx])[::-1]]
if len(bio_out_sorted) >= READOUT_DIM:
    output_idx_cpu = bio_out_sorted[:READOUT_DIM]
else:
    all_by_deg = np.argsort(degrees)[::-1]
    extra = [idx for idx in all_by_deg if idx not in set(bio_out_sorted)]
    output_idx_cpu = np.concatenate([bio_out_sorted, np.array(extra[:READOUT_DIM - len(bio_out_sorted)], dtype=np.int64)])

sparse_format_used = "CPU-CSR"
W_in_cpu = None
W_in_gpu = None

def set_input_weights(w_in_np):
    global W_in_cpu, W_in_gpu
    W_in_cpu = w_in_np.astype(np.float32)
    if use_gpu:
        W_in_gpu = torch.from_numpy(W_in_cpu).to(device)

if use_gpu:
    input_idx_gpu  = torch.from_numpy(input_idx_cpu).to(device)
    output_idx_gpu = torch.from_numpy(output_idx_cpu).to(device)
    try:
        W_gpu = torch.sparse_csr_tensor(
            torch.from_numpy(W_csr.indptr.astype(np.int64)).to(device),
            torch.from_numpy(W_csr.indices.astype(np.int64)).to(device),
            torch.from_numpy(W_csr.data.astype(np.float32)).to(device),
            size=W_csr.shape,
            device=device
        )
        _ = torch.sparse.mm(W_gpu, torch.zeros((n_nodes, 2), dtype=torch.float32, device=device))
        sparse_format_used = "GPU-CSR"
    except Exception:
        W_coo = W_csr.tocoo()
        indices = torch.tensor(np.vstack((W_coo.row, W_coo.col)), dtype=torch.long, device=device)
        values  = torch.tensor(W_coo.data, dtype=torch.float32, device=device)
        W_gpu   = torch.sparse_coo_tensor(indices, values, size=W_coo.shape, device=device).coalesce()
        sparse_format_used = "GPU-COO"
    torch.cuda.synchronize()

t_load = time.perf_counter() - t_load_start
print(f"Tam Beyin Hazır ({sparse_format_used}) | Düğüm: {n_nodes:,} | Kenar: {W_csr.nnz:,} ({t_load:.2f} sn)")

# ==========================================
# 2. Cebirsel Hamle Sadeleştirici (QTM & HTM)
# ==========================================
def simplify_moves(moves):
    curr = list(moves)
    while True:
        out = []
        i = 0
        n = len(curr)
        while i < n:
            axis = curr[i] // 4
            f0 = axis * 2
            f1 = axis * 2 + 1
            c0, c1 = 0, 0
            while i < n and (curr[i] // 4) == axis:
                m = curr[i]
                face = m // 2
                delta = 1 if (m % 2 == 0) else 3
                if face == f0:
                    c0 = (c0 + delta) % 4
                else:
                    c1 = (c1 + delta) % 4
                i += 1
            for f, c in ((f0, c0), (f1, c1)):
                if c == 1:
                    out.append(f * 2)
                elif c == 2:
                    out.extend([f * 2, f * 2])
                elif c == 3:
                    out.append(f * 2 + 1)
        if len(out) == len(curr):
            return out
        curr = out

def count_htm(qtm_moves):
    htm = 0
    i = 0
    n = len(qtm_moves)
    while i < n:
        if i + 1 < n and qtm_moves[i] == qtm_moves[i + 1]:
            htm += 1
            i += 2
        else:
            htm += 1
            i += 1
    return htm

# ==========================================
# 3. 3x3x3 Rubik Küp + Aşama Kısıtları + 19 Kısa LL Makrosu
# ==========================================
class Cube3x3CFOP:
    MOVES = ["U", "U'", "D", "D'", "F", "F'", "B", "B'", "L", "L'", "R", "R'"]
    MOVE_TO_IDX = {m: i for i, m in enumerate(MOVES)}
    INVERSE = {i: (i ^ 1) for i in range(12)}

    STAGE_ALLOWED_MOVES = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        [0, 1, 4, 5, 6, 7, 8, 9, 10, 11],
        [0, 1, 4, 5, 6, 7, 8, 9, 10, 11],
        [0, 1, 6, 7, 8, 9, 10, 11],
        [0, 1, 6, 7, 8, 9],
    ]

    ALL_EDGES = [
        (7, 19), (5, 46), (1, 28), (3, 37),
        (10, 25), (14, 52), (16, 34), (12, 43),
        (23, 48), (21, 41), (30, 50), (32, 39),
    ]
    ALL_CORNERS = [
        (8, 20, 45), (6, 18, 38), (2, 27, 47), (0, 29, 36),
        (11, 26, 51), (9, 24, 44), (17, 33, 53), (15, 35, 42),
    ]

    CROSS_EDGES = [(10, 25), (14, 52), (16, 34), (12, 43)]
    F2L_SLOTS = [
        ("F2L-1 (FR)", (23, 48), (11, 26, 51)),
        ("F2L-2 (FL)", (21, 41), (9, 24, 44)),
        ("F2L-3 (BR)", (30, 50), (17, 33, 53)),
        ("F2L-4 (BL)", (32, 39), (15, 35, 42)),
    ]

    F2L_TRIGGERS = [
        [["R", "U", "R'"], ["R", "U'", "R'"], ["R", "U", "U", "R'"], ["F'", "U", "F"], ["F'", "U'", "F"], ["F'", "U", "U", "F"]],
        [["L'", "U'", "L"], ["L'", "U", "L"], ["L'", "U", "U", "L"], ["F", "U'", "F'"], ["F", "U", "F'"], ["F", "U", "U", "F'"]],
        [["R'", "U'", "R"], ["R'", "U", "R"], ["R'", "U", "U", "R"], ["B", "U'", "B'"], ["B", "U", "B'"], ["B", "U", "U", "B'"]],
        [["L", "U", "L'"], ["L", "U'", "L'"], ["L", "U", "U", "L'"], ["B'", "U", "B"], ["B'", "U'", "B"], ["B'", "U", "U", "B"]],
    ]

    LL_MACRO_DEFS = [
        ("U",            ["U"]),
        ("U'",           ["U'"]),
        ("U2",           ["U", "U"]),
        ("FRURUF",       ["F", "R", "U", "R'", "U'", "F'"]),
        ("FURURF",       ["F", "U", "R", "U'", "R'", "F'"]),
        ("Niklas",       ["R", "U'", "L'", "U", "R'", "U'", "L"]),
        ("InvNiklas",    ["L'", "U", "R", "U'", "L", "U", "R'"]),
        ("Sune",         ["R", "U", "R'", "U", "R", "U", "U", "R'"]),
        ("AntiSune",     ["R", "U", "U", "R'", "U'", "R", "U'", "R'"]),
        ("BackSune",     ["R'", "U'", "R", "U'", "R'", "U", "U", "R"]),
        ("BackAntiSune", ["R'", "U", "U", "R", "U", "R'", "U", "R"]),
        ("T_OLL",        ["R", "U", "R'", "U'", "R'", "F", "R", "F'"]),
        ("Inv_T_OLL",    ["F", "R'", "F'", "R", "U", "R", "U'", "R'"]),
        ("Aa-Perm",      ["R'", "F", "R'", "B", "B", "R", "F'", "R'", "B", "B", "R", "R"]),
        ("Ab-Perm",      ["R", "R", "B", "B", "R", "F", "R'", "B", "B", "R", "F'", "R"]),
        ("H-Perm",       ["L", "R", "U", "U", "L'", "R'", "F'", "B'", "U", "U", "F", "B"]),
        ("Ua-Perm",      ["R", "U'", "R", "U", "R", "U", "R", "U'", "R'", "U'", "R", "R"]),
        ("Ub-Perm",      ["R", "R", "U", "R", "U", "R'", "U'", "R'", "U'", "R'", "U", "R'"]),
        ("T-Perm",       ["R", "U", "R'", "U'", "R'", "F", "R", "R", "U'", "R'", "U'", "R", "U", "R'", "F'"]),
    ]
    LL_MACRO_INV = {
        0: 1, 1: 0, 2: 2, 3: 4, 4: 3, 5: 6, 6: 5, 7: 8, 8: 7,
        9: 10, 10: 9, 11: 12, 12: 11, 13: 14, 14: 13, 15: 15, 16: 17, 17: 16, 18: 18,
    }
    LL_U_MACROS = {0, 1, 2}

    def __init__(self):
        self.solved = np.repeat(np.arange(6, dtype=np.int8), 9)
        self.solved_bytes = self.solved.tobytes()
        self.non_center_idx = np.array([i for i in range(54) if i % 9 != 4], dtype=np.int64)
        self._perms = self._build_perms()
        self._build_stages()
        self._build_ll_macros()
        self.ll_masked_solved = self.mask_for_ll(self.solved)
        self.ll_solved_bytes = self.ll_masked_solved.tobytes()
        self._verify_all()

    def _build_perms(self):
        def make_face_cw(base, strip_cycle):
            p = np.arange(54, dtype=np.int64)
            cw_map = [(0,6),(1,3),(2,0),(3,7),(4,4),(5,1),(6,8),(7,5),(8,2)]
            for dst, src in cw_map:
                p[base + dst] = base + src
            for i in range(4):
                src_s = strip_cycle[i]
                dst_s = strip_cycle[(i + 1) % 4]
                for d, s in zip(dst_s, src_s):
                    p[d] = s
            return p

        pU = make_face_cw(0,  [[18,19,20], [36,37,38], [27,28,29], [45,46,47]])
        pD = make_face_cw(9,  [[24,25,26], [51,52,53], [33,34,35], [42,43,44]])
        pF = make_face_cw(18, [[6,7,8],    [45,48,51], [11,10,9],  [44,41,38]])
        pB = make_face_cw(27, [[2,1,0],    [36,39,42], [15,16,17], [53,50,47]])
        pL = make_face_cw(36, [[0,3,6],    [18,21,24], [9,12,15],  [35,32,29]])
        pR = make_face_cw(45, [[8,5,2],    [27,30,33], [17,14,11], [26,23,20]])

        perms = []
        for p in (pU, pD, pF, pB, pL, pR):
            perms.append(p)
            perms.append(np.argsort(p))
        return perms

    def _build_stages(self):
        self.stages = []
        curr_edges = list(self.CROSS_EDGES)
        curr_corners = []

        def make_stage(name, edges_list, corners_list, allowed_moves):
            goal_stickers = sorted([s for e in edges_list for s in e] + [s for c in corners_list for s in c])
            goal_idx = np.array(goal_stickers, dtype=np.int64)
            masked_solved = np.full(54, -1, dtype=np.int8)
            masked_solved[goal_idx] = self.solved[goal_idx]
            target_edge_colors = {frozenset((int(self.solved[a]), int(self.solved[b]))) for a, b in edges_list}
            target_corner_colors = {frozenset((int(self.solved[a]), int(self.solved[b]), int(self.solved[c]))) for a, b, c in corners_list}
            return {
                "name": name,
                "goal_idx": goal_idx,
                "goal_vals": self.solved[goal_idx].copy(),
                "masked_solved": masked_solved,
                "target_edges": target_edge_colors,
                "target_corners": target_corner_colors,
                "allowed_moves": allowed_moves,
            }

        self.stages.append(make_stage("Beyaz Artı (Cross)", curr_edges, curr_corners, self.STAGE_ALLOWED_MOVES[0]))
        for idx, (name, edge_slot, corner_slot) in enumerate(self.F2L_SLOTS, start=1):
            curr_edges.append(edge_slot)
            curr_corners.append(corner_slot)
            self.stages.append(make_stage(name, curr_edges, curr_corners, self.STAGE_ALLOWED_MOVES[idx]))

        self.f2l_all_idx = self.stages[-1]["goal_idx"]

    def _build_ll_macros(self):
        self.ll_macro_moves = []
        self.ll_macro_perms = []
        self.ll_macro_costs = []
        for _, move_names in self.LL_MACRO_DEFS:
            m_idxs = [self.MOVE_TO_IDX[m] for m in move_names]
            self.ll_macro_moves.append(m_idxs)
            self.ll_macro_costs.append(len(m_idxs))
            p = np.arange(54, dtype=np.int64)
            for m in m_idxs:
                p = p[self._perms[m]]
            self.ll_macro_perms.append(p)

    def _verify_all(self):
        for m in range(12):
            s = self.solved.copy()
            for _ in range(4):
                s = self.apply_move(s, m)
            assert np.array_equal(s, self.solved)

        for i, p in enumerate(self.ll_macro_perms):
            s = self.solved[p]
            name = self.LL_MACRO_DEFS[i][0]
            assert np.array_equal(s[self.f2l_all_idx], self.solved[self.f2l_all_idx]), f"Makro {name} F2L bozuyor!"
            assert np.all(self.ll_masked_solved[p][self.f2l_all_idx] == -1)
            inv_i = self.LL_MACRO_INV[i]
            assert self.ll_macro_costs[i] == self.ll_macro_costs[inv_i], f"Makro {name} ters maliyeti eşitsiz!"
            assert np.array_equal(s[self.ll_macro_perms[inv_i]], self.solved), f"Makro {name} tersi hatalı!"

    def apply_move(self, state, move_idx):
        return state[self._perms[move_idx]]

    def apply_seq(self, state, move_idxs):
        s = state.copy()
        for m in move_idxs:
            s = s[self._perms[m]]
        return s

    def mask_for_stage(self, state, stage_id):
        if stage_id == 5:
            return self.mask_for_ll(state)
        st = self.stages[stage_id]
        masked = np.full(54, -1, dtype=np.int8)
        t_edges = st["target_edges"]
        t_corners = st["target_corners"]

        for a, b in self.ALL_EDGES:
            if frozenset((int(state[a]), int(state[b]))) in t_edges:
                masked[a] = state[a]
                masked[b] = state[b]
        for a, b, c in self.ALL_CORNERS:
            if frozenset((int(state[a]), int(state[b]), int(state[c]))) in t_corners:
                masked[a] = state[a]
                masked[b] = state[b]
                masked[c] = state[c]
        return masked

    def mask_for_ll(self, state):
        masked = state.copy()
        masked[self.f2l_all_idx] = -1
        return masked

    def scramble(self, depth, rng):
        state = self.solved.copy()
        history = []
        for _ in range(depth):
            valid = [
                m for m in range(12)
                if (not history or m != self.INVERSE[history[-1]])
                and not (len(history) >= 2 and history[-1] == history[-2] == m)
            ]
            m = int(rng.choice(valid))
            state = self.apply_move(state, m)
            history.append(m)
        return state, history

    def parse_scramble(self, text):
        tokens = text.strip().split()
        moves = []
        for tok in tokens:
            t = tok.strip().upper().replace("’", "'")
            if not t:
                continue
            if t.endswith("2") and t[:-1] in self.MOVE_TO_IDX:
                m = self.MOVE_TO_IDX[t[:-1]]
                moves.extend([m, m])
            elif t in self.MOVE_TO_IDX:
                moves.append(self.MOVE_TO_IDX[t])
            else:
                raise ValueError(f"Geçersiz hamle: '{tok}' (Geçerli: U, D, F, B, L, R + opsiyonel ' veya 2)")
        return moves

# ==========================================
# 4. Aşama Veri Üreticileri (F2L + 19-Makrolu QTM-Dijkstra LL)
# ==========================================
def generate_stage_dataset(cube, stage_id, n_samples, max_depth, seed, exclude_keys=None):
    rng = np.random.default_rng(seed)
    st = cube.stages[stage_id]
    base_masked = st["masked_solved"]
    allowed_moves = st["allowed_moves"]
    seen = {}
    if exclude_keys is None:
        exclude_keys = set()
    if base_masked.tobytes() not in exclude_keys:
        seen[base_masked.tobytes()] = 0

    is_f2l = stage_id >= 1
    triggers = []
    if is_f2l:
        for slot_i in range(stage_id - 1, 4):
            for seq_names in cube.F2L_TRIGGERS[slot_i]:
                triggers.append([cube.MOVE_TO_IDX[m] for m in seq_names])

    while len(seen) < n_samples:
        state = base_masked.copy()
        if is_f2l and rng.random() < 0.75:
            d = 0
            while d < max_depth and len(seen) < n_samples:
                if rng.random() < 0.45:
                    seq = [int(rng.choice([0, 1]))]
                else:
                    seq = triggers[int(rng.integers(0, len(triggers)))]
                for m in seq:
                    state = state[cube._perms[m]]
                    d += 1
                    key = state.tobytes()
                    if key not in exclude_keys and (key not in seen or d < seen[key]):
                        seen[key] = d
                    if d >= max_depth or len(seen) >= n_samples:
                        break
        else:
            history = []
            for d in range(1, max_depth + 1):
                valid = [
                    m for m in allowed_moves
                    if (not history or m != cube.INVERSE[history[-1]])
                    and not (len(history) >= 2 and history[-1] == history[-2] == m)
                ]
                m = int(rng.choice(valid))
                state = state[cube._perms[m]]
                history.append(m)
                key = state.tobytes()
                if key not in exclude_keys and (key not in seen or d < seen[key]):
                    seen[key] = d
                if len(seen) >= n_samples:
                    break

    keys = list(seen.keys())
    states_nc = np.array([np.frombuffer(k, dtype=np.int8)[cube.non_center_idx] for k in keys], dtype=np.int8)
    y_dist = np.array([seen[k] for k in keys], dtype=np.float32)
    return states_nc, y_dist, set(keys)

def generate_ll_qtm_dataset(cube, test_size=8000, seed=42):
    dist = {cube.ll_solved_bytes: 0}
    counter = 0
    pq = [(0, counter, cube.ll_masked_solved)]
    macro_perms = cube.ll_macro_perms
    macro_costs = cube.ll_macro_costs

    while pq:
        d, _, state = heapq.heappop(pq)
        key = state.tobytes()
        if d > dist[key]:
            continue
        for p, cost in zip(macro_perms, macro_costs):
            nd = d + cost
            ns = state[p]
            nkey = ns.tobytes()
            prev = dist.get(nkey)
            if prev is None or nd < prev:
                dist[nkey] = nd
                counter += 1
                heapq.heappush(pq, (nd, counter, ns))

    keys = list(dist.keys())
    states_nc = np.array([np.frombuffer(k, dtype=np.int8)[cube.non_center_idx] for k in keys], dtype=np.int8)
    y_dist = np.array([dist[k] for k in keys], dtype=np.float32)
    print(f"    LL Dijkstra Uzayı: {len(keys):,} durum | Ort: {y_dist.mean():.2f} QTM | Maks: {int(y_dist.max())} QTM")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(keys))
    te_idx = perm[:test_size]
    tr_idx = perm[test_size:]
    return states_nc[tr_idx], y_dist[tr_idx], states_nc[te_idx], y_dist[te_idx]

# ==========================================
# 5. Maske Destekli GPU Rezervuar Motoru
# ==========================================
@torch.no_grad()
def _reservoir_forward_gpu_batch(states_nc_batch, steps=RESERVOIR_STEPS):
    bs = states_nc_batch.shape[0]
    nc_t = torch.from_numpy(states_nc_batch).to(device, dtype=torch.long, non_blocking=True)
    nc_t = torch.where(nc_t < 0, torch.tensor(6, device=device, dtype=torch.long), nc_t)
    u_batch = F.one_hot(nc_t, num_classes=7)[:, :, :6].reshape(bs, INPUT_DIM).float().T

    U_input = torch.zeros((n_nodes, bs), dtype=torch.float32, device=device)
    U_input[input_idx_gpu, :] = W_in_gpu @ u_batch

    x = torch.zeros((n_nodes, bs), dtype=torch.float32, device=device)
    for _ in range(steps):
        x = torch.tanh(torch.sparse.mm(W_gpu, x) + U_input)

    return x[output_idx_gpu, :].T.contiguous()

@torch.no_grad()
def _reservoir_full_forward(states_nc_batch, steps=RESERVOIR_STEPS):
    """Tüm 21.624 nöronun tam aktivasyon matrisini döndürür: shape (bs, n_nodes)."""
    bs = states_nc_batch.shape[0]
    if use_gpu:
        nc_t = torch.from_numpy(states_nc_batch).to(device, dtype=torch.long, non_blocking=True)
        nc_t = torch.where(nc_t < 0, torch.tensor(6, device=device, dtype=torch.long), nc_t)
        u_batch = F.one_hot(nc_t, num_classes=7)[:, :, :6].reshape(bs, INPUT_DIM).float().T
        U_input = torch.zeros((n_nodes, bs), dtype=torch.float32, device=device)
        U_input[input_idx_gpu, :] = W_in_gpu @ u_batch
        x = torch.zeros((n_nodes, bs), dtype=torch.float32, device=device)
        for _ in range(steps):
            x = torch.tanh(torch.sparse.mm(W_gpu, x) + U_input)
        return x.T.cpu().numpy()
    arr = states_nc_batch.copy()
    arr[arr < 0] = 6
    eye7 = np.eye(7, dtype=np.float32)[:, :6]
    u_b = eye7[arr].reshape(bs, INPUT_DIM).T
    U_in = np.zeros((n_nodes, bs), dtype=np.float32)
    U_in[input_idx_cpu, :] = W_in_cpu @ u_b
    x = np.zeros((n_nodes, bs), dtype=np.float32)
    for _ in range(steps):
        x = np.tanh(W_csr @ x + U_in)
    return x.T

@torch.no_grad()
def extract_features_gpu(states_nc, steps=RESERVOIR_STEPS, batch_size=BATCH_SIZE_GPU):
    n_samples = states_nc.shape[0]
    outputs = np.zeros((n_samples, len(output_idx_cpu)), dtype=np.float32)
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        if use_gpu:
            outputs[start:end] = _reservoir_forward_gpu_batch(states_nc[start:end], steps=steps).cpu().numpy()
        else:
            bs = end - start
            arr = states_nc[start:end].copy()
            arr[arr < 0] = 6
            eye7 = np.eye(7, dtype=np.float32)[:, :6]
            u_b = eye7[arr].reshape(bs, INPUT_DIM).T
            U_in = np.zeros((n_nodes, bs), dtype=np.float32)
            U_in[input_idx_cpu, :] = W_in_cpu @ u_b
            x = np.zeros((n_nodes, bs), dtype=np.float32)
            for _ in range(steps):
                x = np.tanh(W_csr @ x + U_in)
            outputs[start:end] = x[output_idx_cpu, :].T
    return outputs

@torch.no_grad()
def reservoir_and_predict(states_nc, booster, steps=RESERVOIR_STEPS, batch_size=BATCH_SIZE_GPU):
    n_samples = states_nc.shape[0]
    preds = np.empty(n_samples, dtype=np.float32)
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        feat = extract_features_gpu(states_nc[start:end], steps=steps, batch_size=batch_size)
        preds[start:end] = booster.inplace_predict(feat)
    return preds

# ==========================================
# 6. İki Aşamalı Yedekli BWAS Çözücüler
# ==========================================
def solve_masked_stage_bwas(cube, full_state, stage_id, booster, weight=1.50, batch_width=128, max_expansions=8000):
    st = cube.stages[stage_id]
    goal_idx = st["goal_idx"]
    goal_vals = st["goal_vals"]
    allowed_moves = st["allowed_moves"]

    if np.array_equal(full_state[goal_idx], goal_vals):
        return []

    start_masked = cube.mask_for_stage(full_state, stage_id)
    start_key = start_masked.tobytes()

    h0 = float(reservoir_and_predict(start_masked[cube.non_center_idx][None, :], booster)[0])
    counter = 0
    heap = [(weight * h0, counter, 0, start_masked, [])]
    best_g = {start_key: 0}
    expanded = 0
    perms = cube._perms
    inv = cube.INVERSE

    while heap and expanded < max_expansions:
        popped = [heapq.heappop(heap) for _ in range(min(batch_width, len(heap)))]
        new_states, new_paths, new_gs = [], [], []
        best_sol = None

        for _, _, g, m_state, path in popped:
            expanded += 1
            last_m = path[-1] if path else -1
            sec_m = path[-2] if len(path) >= 2 else -1
            next_g = g + 1

            for m in allowed_moves:
                if last_m != -1 and m == inv[last_m]:
                    continue
                if last_m == sec_m == m:
                    continue

                ns = m_state[perms[m]]
                if np.array_equal(ns[goal_idx], goal_vals):
                    cand = path + [m]
                    if best_sol is None or len(cand) < len(best_sol):
                        best_sol = cand
                    continue

                key = ns.tobytes()
                prev_g = best_g.get(key)
                if prev_g is None or next_g < prev_g:
                    best_g[key] = next_g
                    new_states.append(ns)
                    new_paths.append(path + [m])
                    new_gs.append(next_g)

        if best_sol is not None:
            return best_sol
        if not new_states:
            continue

        states_nc = np.asarray(new_states, dtype=np.int8)[:, cube.non_center_idx]
        h_preds = reservoir_and_predict(states_nc, booster)

        for ns, np_path, ng, h_val in zip(new_states, new_paths, new_gs, h_preds):
            counter += 1
            heapq.heappush(heap, (ng + weight * float(h_val), counter, ng, ns, np_path))

    return None

def solve_ll_qtm_bwas(cube, full_state, booster, weight=1.25, batch_width=128, max_expansions=12000):
    start_ll = cube.mask_for_ll(full_state)
    start_key = start_ll.tobytes()
    if start_key == cube.ll_solved_bytes:
        return []

    h0 = float(reservoir_and_predict(start_ll[cube.non_center_idx][None, :], booster)[0])
    counter = 0
    heap = [(weight * h0, counter, 0, start_ll, [])]
    best_g = {start_key: 0}
    expanded = 0
    macro_perms = cube.ll_macro_perms
    macro_costs = cube.ll_macro_costs
    macro_inv = cube.LL_MACRO_INV
    u_macros = cube.LL_U_MACROS
    n_macros = len(macro_perms)
    ll_solved_bytes = cube.ll_solved_bytes

    while heap and expanded < max_expansions:
        popped = [heapq.heappop(heap) for _ in range(min(batch_width, len(heap)))]
        new_states, new_paths, new_gs = [], [], []
        best_sol_moves = None

        for _, _, g, state, path in popped:
            expanded += 1
            last_m = path[-1] if path else -1

            for m in range(n_macros):
                if last_m != -1:
                    if m == macro_inv[last_m]:
                        continue
                    if last_m in u_macros and m in u_macros:
                        continue

                next_g = g + macro_costs[m]
                ns = state[macro_perms[m]]
                key = ns.tobytes()

                if key == ll_solved_bytes:
                    elem_moves = []
                    for mm in (path + [m]):
                        elem_moves.extend(cube.ll_macro_moves[mm])
                    elem_moves = simplify_moves(elem_moves)
                    if best_sol_moves is None or len(elem_moves) < len(best_sol_moves):
                        best_sol_moves = elem_moves
                    continue

                prev_g = best_g.get(key)
                if prev_g is None or next_g < prev_g:
                    best_g[key] = next_g
                    new_states.append(ns)
                    new_paths.append(path + [m])
                    new_gs.append(next_g)

        if best_sol_moves is not None:
            return best_sol_moves
        if not new_states:
            continue

        states_nc = np.asarray(new_states, dtype=np.int8)[:, cube.non_center_idx]
        h_preds = reservoir_and_predict(states_nc, booster)

        for ns, np_path, ng, h_val in zip(new_states, new_paths, new_gs, h_preds):
            counter += 1
            heapq.heappush(heap, (ng + weight * float(h_val), counter, ng, ns, np_path))

    return None

def solve_full_cfop(cube, scrambled_state, boosters):
    state = scrambled_state.copy()
    raw_moves = []
    stage_lengths = []
    fallback_used = np.zeros(6, dtype=np.int64)

    stage_passes = [
        [(1.20, 8000),  (1.80, 14000)],
        [(1.50, 8000),  (1.95, 18000)],
        [(1.50, 8000),  (1.95, 18000)],
        [(1.50, 8000),  (1.95, 18000)],
        [(1.50, 8000),  (1.95, 18000)],
    ]
    ll_passes = [(1.25, 12000), (1.65, 18000)]

    for s_id in range(5):
        moves = None
        for pass_idx, (w, budget) in enumerate(stage_passes[s_id]):
            moves = solve_masked_stage_bwas(
                cube, state, s_id, boosters[s_id],
                weight=w, max_expansions=budget
            )
            if moves is not None:
                if pass_idx > 0:
                    fallback_used[s_id] = 1
                break
        if moves is None:
            return None, None, s_id, stage_lengths, fallback_used
        moves = simplify_moves(moves)
        state = cube.apply_seq(state, moves)
        raw_moves.extend(moves)
        stage_lengths.append(len(moves))

    ll_moves = None
    for pass_idx, (w, budget) in enumerate(ll_passes):
        ll_moves = solve_ll_qtm_bwas(
            cube, state, boosters[5],
            weight=w, max_expansions=budget
        )
        if ll_moves is not None:
            if pass_idx > 0:
                fallback_used[5] = 1
            break
    if ll_moves is None:
        return None, None, 5, stage_lengths, fallback_used

    state = cube.apply_seq(state, ll_moves)
    raw_moves.extend(ll_moves)
    stage_lengths.append(len(ll_moves))

    net_moves = simplify_moves(raw_moves)
    assert np.array_equal(cube.apply_seq(scrambled_state, net_moves), cube.solved), "Sadeleştirilmiş çözüm doğrulama hatası!"
    return net_moves, len(raw_moves), 6, stage_lengths, fallback_used

# ==========================================
# 7. Model Eğitimi, Canlı Skor Kıyaslaması ve En İyiyi Tutma
# ==========================================
def load_booster(path):
    b = xgb.Booster()
    b.load_model(path)
    if use_gpu:
        b.set_param({"device": "cuda"})
    return b

def load_scores(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_scores(path, scores_dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(scores_dict, f, indent=2)

cube = Cube3x3CFOP()
STAGE_CONFIGS = [
    ("0_Cross",          40000, 6000,  8),
    ("1_F2L_FR",         55000, 8000, 11),
    ("2_F2L_FL",         55000, 8000, 12),
    ("3_F2L_BR",         65000, 8000, 14),
    ("4_F2L_BL",         65000, 8000, 14),
    ("5_LastLay_qtm_v2", 54208, 8000,  0),
]

meta_file = os.path.join(SAVE_DIR, "cfop_meta.npz")
scores_file = os.path.join(SAVE_DIR, "cfop_scores.json")
saved_scores = load_scores(scores_file)

all_saved = os.path.exists(meta_file) and all(
    os.path.exists(os.path.join(SAVE_DIR, f"{cfg[0]}.json")) for cfg in STAGE_CONFIGS
)

use_existing = False
if all_saved:
    print(f"\nKayıtlı CFOP v4 modelleri bulundu ({SAVE_DIR}):")
    if saved_scores:
        for s_name, _, _, _ in STAGE_CONFIGS:
            info = saved_scores.get(s_name)
            if info:
                print(f"  - {s_name:16s} | En İyi R²: {info['r2']:.4f} | MAE: {info['mae']:.3f} | Seed: {info['seed']}")
    else:
        print("  (Henüz skor kaydı yok; 'h' seçerseniz mevcut dosyalar sabit test setinde canlı kıyaslanır.)")
    ans = input("Önceki kayıtlı modelleri kullanmak ister misiniz? (e/h): ").strip().lower()
    if ans in ("e", "evet", "y", "yes"):
        use_existing = True

boosters = []
t_train_all = 0.0

if use_existing:
    meta = np.load(meta_file)
    set_input_weights(meta["W_in"])
    for cfg in STAGE_CONFIGS:
        boosters.append(load_booster(os.path.join(SAVE_DIR, f"{cfg[0]}.json")))
    print("Kayıtlı en iyi CFOP v4 modelleri yüklendi.")
else:
    os.makedirs(SAVE_DIR, exist_ok=True)
    run_seed = int(time.time()) % 100000

    if os.path.exists(meta_file):
        meta = np.load(meta_file)
        set_input_weights(meta["W_in"])
        print(f"\nMevcut rezervuar W_in korundu. Aşama bazlı yeni adaylar eğitiliyor (Seed: {run_seed})...")
    else:
        rng_in = np.random.default_rng(42)
        w_in_np = (rng_in.standard_normal((len(input_idx_cpu), INPUT_DIM)) / np.sqrt(20.0)).astype(np.float32)
        set_input_weights(w_in_np)
        np.savez(meta_file, W_in=w_in_np)
        print(f"\nİlk rezervuar W_in oluşturuldu ve kaydedildi. Modeller eğitiliyor (Seed: {run_seed})...")

    t_tr_start = time.perf_counter()
    print("--- 6 AŞAMALI CFOP v4 EĞİTİM VE ESKİ/YENİ SKOR KIYASLAMASI ---")
    updated_count = 0

    for s_id, (s_name, n_tr, n_te, max_d) in enumerate(STAGE_CONFIGS):
        t_s = time.perf_counter()
        model_path = os.path.join(SAVE_DIR, f"{s_name}.json")
        has_old = os.path.exists(model_path)

        if s_id < 5:
            te_nc, y_te, te_keys = generate_stage_dataset(cube, s_id, n_te, max_d, TEST_SEED + s_id)
            tr_nc, y_tr, _       = generate_stage_dataset(cube, s_id, n_tr, max_d, run_seed + s_id, exclude_keys=te_keys)
        else:
            tr_nc, y_tr, te_nc, y_te = generate_ll_qtm_dataset(cube, test_size=n_te, seed=TEST_SEED)

        X_tr = extract_features_gpu(tr_nc)
        X_te = extract_features_gpu(te_nc)

        model = XGBRegressor(
            n_estimators=750 if s_id == 5 else 650,
            max_depth=8,
            learning_rate=0.06,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            tree_method="hist",
            device="cuda" if use_gpu else "cpu",
            random_state=run_seed + s_id
        )
        model.fit(X_tr, y_tr)
        new_preds = model.predict(X_te)
        new_r2 = float(r2_score(y_te, new_preds))
        new_mae = float(mean_absolute_error(y_te, new_preds))
        dt_s = time.perf_counter() - t_s

        if has_old:
            old_booster = load_booster(model_path)
            old_preds = old_booster.inplace_predict(X_te)
            old_r2 = float(r2_score(y_te, old_preds))
            old_mae = float(mean_absolute_error(y_te, old_preds))

            is_better = (new_r2 > old_r2) or (abs(new_r2 - old_r2) < 1e-6 and new_mae < old_mae)
            if is_better:
                model.save_model(model_path)
                chosen_booster = model.get_booster()
                if use_gpu:
                    chosen_booster.set_param({"device": "cuda"})
                saved_scores[s_name] = {"r2": round(new_r2, 5), "mae": round(new_mae, 4), "seed": int(run_seed + s_id)}
                updated_count += 1
                verdict = f"YENİ KAYDEDİLDİ (+{new_r2 - old_r2:.4f} R²)"
            else:
                chosen_booster = old_booster
                old_seed = saved_scores.get(s_name, {}).get("seed", -1)
                saved_scores[s_name] = {"r2": round(old_r2, 5), "mae": round(old_mae, 4), "seed": old_seed}
                verdict = f"ESKİ KORUNDU ({new_r2 - old_r2:+.4f} R²)"

            boosters.append(chosen_booster)
            print(
                f"  [{s_name:16s}] Eski R²:{old_r2:.4f} (MAE:{old_mae:.3f}) | "
                f"Yeni R²:{new_r2:.4f} (MAE:{new_mae:.3f}) -> {verdict} ({dt_s:5.2f} sn)"
            )
        else:
            model.save_model(model_path)
            chosen_booster = model.get_booster()
            if use_gpu:
                chosen_booster.set_param({"device": "cuda"})
            boosters.append(chosen_booster)
            saved_scores[s_name] = {"r2": round(new_r2, 5), "mae": round(new_mae, 4), "seed": int(run_seed + s_id)}
            updated_count += 1
            print(
                f"  [{s_name:16s}] İlk model kaydedildi | R²:{new_r2:.4f} (MAE:{new_mae:.3f}) ({dt_s:5.2f} sn)"
            )

    save_scores(scores_file, saved_scores)
    t_train_all = time.perf_counter() - t_tr_start
    print(f">> Kıyaslama tamamlandı: {updated_count}/6 aşama güncellendi, en iyi modeller aktif edildi.")

# ==========================================
# 8. Terminal Test Fonksiyonu
# ==========================================
def run_terminal_benchmark():
    n_in = input("\nTest edilecek küp sayısı [varsayılan: 20]: ").strip()
    N_TRIALS = int(n_in) if n_in.isdigit() and int(n_in) > 0 else 20
    SCRAMBLE_DEPTH = 20
    LOG_EVERY = max(1, min(10, N_TRIALS // 5)) if N_TRIALS >= 10 else 1

    t_solve_start = time.perf_counter()
    test_rng = np.random.default_rng(2026)

    solved_total = 0
    stage_pass_counts = np.zeros(6, dtype=np.int64)
    fallback_counts = np.zeros(6, dtype=np.int64)
    raw_qtm_counts, net_qtm_counts, htm_counts = [], [], []
    cube_times = []
    stage_move_sums = np.zeros(6, dtype=np.float64)

    print(f"\n--- CFOP v4 TESTİ ({N_TRIALS} Küp, {SCRAMBLE_DEPTH} Hamle Karıştırma) ---")
    for i in range(N_TRIALS):
        t_c = time.perf_counter()
        scrambled, _ = cube.scramble(SCRAMBLE_DEPTH, test_rng)
        net_sol, raw_len, passed_stages, st_lens, fb_used = solve_full_cfop(cube, scrambled, boosters)
        dt_c = time.perf_counter() - t_c
        cube_times.append(dt_c)
        fallback_counts += fb_used

        for k in range(passed_stages):
            stage_pass_counts[k] += 1

        if net_sol is not None:
            solved_total += 1
            raw_qtm_counts.append(raw_len)
            net_qtm_counts.append(len(net_sol))
            htm_counts.append(count_htm(net_sol))
            stage_move_sums += np.array(st_lens)
            if i < 5:
                fb_tag = f" | Yedek: {int(fb_used.sum())}" if fb_used.sum() > 0 else ""
                print(
                    f"  Küp #{i+1:2d}: ÇÖZÜLDÜ | Net: {len(net_sol):2d} QTM / {htm_counts[-1]:2d} HTM "
                    f"(Cross:{st_lens[0]}, F2L:{sum(st_lens[1:5])}, LL:{st_lens[5]}){fb_tag} | {dt_c:.2f} sn"
                )
        else:
            print(f"  [!] Küp #{i+1:3d}: Tıkandı -> {STAGE_CONFIGS[passed_stages][0]} ({dt_c:.2f} sn)")

        done = i + 1
        if N_TRIALS > 20 and (done % LOG_EVERY == 0 or done == N_TRIALS):
            elapsed = time.perf_counter() - t_solve_start
            eta = (elapsed / done) * (N_TRIALS - done)
            avg_q = float(np.mean(net_qtm_counts)) if net_qtm_counts else 0.0
            avg_h = float(np.mean(htm_counts)) if htm_counts else 0.0
            print(
                f"  [{done:3d}/{N_TRIALS}] Çözülen: {solved_total:3d}/{done:3d} (%{solved_total/done*100:5.1f}) "
                f"| Ort: {avg_q:4.1f} QTM / {avg_h:4.1f} HTM | Kalan: ~{eta:4.1f} sn"
            )

    t_solve = time.perf_counter() - t_solve_start
    t_total = time.perf_counter() - t_total_start

    print(f"\n--- CFOP v4 AŞAMA BAŞARI RAPORU ({N_TRIALS} Küp, {SCRAMBLE_DEPTH} Hamle) ---")
    for k, cfg in enumerate(STAGE_CONFIGS):
        avg_m = (stage_move_sums[k] / solved_total) if solved_total > 0 else 0.0
        print(
            f"  {cfg[0]:16s}: {stage_pass_counts[k]:3d}/{N_TRIALS} (%{stage_pass_counts[k]/N_TRIALS*100:5.1f}) "
            f"| Ort: {avg_m:4.1f} QTM | Yedek Geçiş: {fallback_counts[k]:2d}"
        )

    print("-" * 74)
    print(f"GENEL ÇÖZÜM ORANI : {solved_total}/{N_TRIALS} (%{solved_total/N_TRIALS*100:.2f})")
    if net_qtm_counts:
        rq, nq, hc = np.array(raw_qtm_counts), np.array(net_qtm_counts), np.array(htm_counts)
        print(f"HAM QTM           : Ort: {rq.mean():.1f} | Min: {rq.min()} | Max: {rq.max()}")
        print(f"NET QTM (Sade)    : Ort: {nq.mean():.1f} | Medyan: {np.median(nq):.1f} | Min: {nq.min()} | Max: {nq.max()} (-{rq.mean()-nq.mean():.1f} iptal)")
        print(f"NET HTM (WCA)     : Ort: {hc.mean():.1f} | Medyan: {np.median(hc):.1f} | Min: {hc.min()} | Max: {hc.max()}")
    ct = np.array(cube_times)
    print(f"KÜP BAŞINA SÜRE   : Ort: {ct.mean():.2f} sn | Medyan: {np.median(ct):.2f} sn | Max: {ct.max():.2f} sn")
    print(f"Eğitim Süresi     : {t_train_all:.2f} sn | Test Süresi: {t_solve:.2f} sn | Toplam: {t_total:.2f} sn")

# ==========================================
# 9. 3D WebGL Görselleştirici & GPU-Güvenli Kesintisiz HTTP Sunucusu
# ==========================================
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<title>Drosophila Tam Beyin 3D — Rubik Küp CFOP Görselleştirici</title>
<style>
  :root {
    --bg: #070b14; --panel: #0f1626; --border: #1e293b;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg); color: var(--text);
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    height: 100vh; display: flex; flex-direction: column; overflow: hidden;
  }
  header {
    display: flex; align-items: center; gap: 10px; padding: 10px 16px;
    background: var(--panel); border-bottom: 1px solid var(--border); flex-wrap: wrap;
  }
  header h1 { font-size: 15px; font-weight: 700; color: #f8fafc; white-space: nowrap; }
  .badge {
    font-size: 11px; padding: 3px 8px; border-radius: 999px;
    background: #172554; color: #93c5fd; border: 1px solid #1d4ed8; white-space: nowrap;
  }
  .badge.green { background: #064e3b; color: #6ee7b7; border-color: #059669; }
  .scramble-box { display: flex; gap: 6px; flex: 1; min-width: 340px; max-width: 680px; margin-left: auto; }
  input[type="text"] {
    flex: 1; background: #090e1a; border: 1px solid #334155; color: #f1f5f9;
    padding: 6px 10px; border-radius: 6px; font-size: 12px; font-family: monospace;
  }
  button {
    background: #1e293b; color: #f8fafc; border: 1px solid #334155;
    padding: 6px 11px; border-radius: 6px; font-size: 12px; cursor: pointer;
    font-weight: 600; transition: 0.15s; white-space: nowrap;
  }
  button:hover { background: #334155; }
  button.primary { background: #0284c7; border-color: #0369a1; }
  button.primary:hover { background: #0369a1; }
  button.active { background: #7c3aed; border-color: #8b5cf6; }
  button:disabled { opacity: 0.45; cursor: wait; }

  .main-grid {
    flex: 1; display: grid; grid-template-columns: 1fr 1.25fr 330px;
    gap: 8px; padding: 8px; min-height: 0;
  }
  .viewport-card {
    position: relative; background: #050811; border: 1px solid var(--border);
    border-radius: 10px; overflow: hidden; display: flex; flex-direction: column;
  }
  .vp-header {
    position: absolute; top: 10px; left: 12px; right: 12px; z-index: 5;
    display: flex; justify-content: space-between; align-items: flex-start; pointer-events: none;
  }
  .vp-title {
    background: rgba(15, 22, 38, 0.82); backdrop-filter: blur(6px);
    padding: 6px 10px; border-radius: 8px; border: 1px solid rgba(51,65,85,0.7);
  }
  .vp-title h2 { font-size: 13px; color: #f8fafc; }
  .vp-title p { font-size: 11px; color: var(--muted); margin-top: 2px; }
  .vp-tools { display: flex; gap: 6px; pointer-events: auto; }
  .vp-tools button { padding: 4px 9px; font-size: 11px; background: rgba(15,22,38,0.88); }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; }
  canvas:active { cursor: grabbing; }

  .brain-label {
    position: absolute; pointer-events: none; font-size: 10px; font-weight: 700;
    padding: 2px 6px; border-radius: 4px; background: rgba(7, 11, 20, 0.78);
    border: 1px solid rgba(255,255,255,0.16); white-space: nowrap;
    transform: translate(-50%, -50%); transition: opacity 0.2s;
  }

  .sidebar {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px; display: flex; flex-direction: column; gap: 12px; overflow-y: auto;
  }
  .sec-title { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 700; }
  .stat-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .stat-box { background: #090e1a; border: 1px solid #1e293b; border-radius: 8px; padding: 8px; }
  .stat-box .lbl { font-size: 10px; color: var(--muted); }
  .stat-box .val { font-size: 17px; font-weight: 700; color: #f8fafc; margin-top: 2px; }

  .reg-item { margin-bottom: 7px; }
  .reg-head { display: flex; justify-content: space-between; font-size: 11px; margin-bottom: 3px; }
  .reg-bar-bg { height: 7px; background: #1e293b; border-radius: 4px; overflow: hidden; }
  .reg-bar-fill { height: 100%; border-radius: 4px; transition: width 0.18s ease-out; }

  table.neurons { width: 100%; border-collapse: collapse; font-size: 11px; }
  table.neurons th { text-align: left; color: var(--muted); font-weight: 600; padding: 3px 4px; border-bottom: 1px solid #1e293b; }
  table.neurons td { padding: 4px; border-bottom: 1px solid rgba(30,41,59,0.5); font-family: monospace; }
  .dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 5px; }

  .move-strip {
    display: flex; flex-wrap: wrap; gap: 4px; max-height: 110px; overflow-y: auto;
    background: #090e1a; border: 1px solid #1e293b; border-radius: 8px; padding: 6px;
  }
  .m-chip {
    font-size: 11px; font-family: monospace; padding: 2px 6px; border-radius: 4px;
    background: #1e293b; color: #cbd5e1; cursor: pointer;
  }
  .m-chip.done { background: #0f2942; color: #7dd3fc; }
  .m-chip.curr { background: #f59e0b; color: #070b14; font-weight: 800; }

  footer {
    background: var(--panel); border-top: 1px solid var(--border);
    padding: 10px 16px; display: flex; align-items: center; gap: 12px;
  }
  #scrubber { flex: 1; accent-color: #38bdf8; cursor: pointer; }
  .speed-wrap { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); }
  #overlay {
    position: fixed; inset: 0; background: rgba(7,11,20,0.82); backdrop-filter: blur(4px);
    display: flex; align-items: center; justify-content: center; z-index: 99;
    font-size: 15px; font-weight: 600; color: #38bdf8;
  }
  .hidden { display: none !important; }
</style>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
</head>
<body>
<div id="overlay">Drosophila Tam Beyin &amp; 3D Küp yükleniyor...</div>

<header>
  <h1>Drosophila melanogaster Tam Beyin — 3D CFOP Çözücü</h1>
  <span class="badge" id="metaBadge">21,624 Nöron</span>
  <span class="badge green" id="cubeCountBadge">Küp #0</span>
  <div class="scramble-box">
    <input type="text" id="scrambleInput" placeholder="Özel WCA karıştırma (ör: R U2 F' L D B2)..." />
    <button id="solveBtn">Girileni Çöz</button>
    <button class="primary" id="newCubeBtn">Yeni Küp</button>
    <button id="autoNextBtn" class="active">Sürekli: AÇIK</button>
  </div>
</header>

<div class="main-grid">
  <div class="viewport-card" id="cubeCard">
    <div class="vp-header">
      <div class="vp-title">
        <h2 id="stageTitle">Aşama: —</h2>
        <p id="moveSubtitle">Sürükle: Döndür | Tekerlek: Yakınlaştır</p>
      </div>
      <div class="vp-tools">
        <button id="maskToggleBtn" title="Beynin şu an odaklandığı etiketleri vurgular">Dikkat Maskesi: KAPALI</button>
      </div>
    </div>
    <canvas id="cubeCanvas"></canvas>
  </div>

  <div class="viewport-card" id="brainCard">
    <div class="vp-header">
      <div class="vp-title">
        <h2>Drosophila Konnektom Aktivitesi (3D)</h2>
        <p id="brainSubtitle">Bölge Bazlı Normalleştirilmiş Ateşleme</p>
      </div>
      <div class="vp-tools">
        <button id="modeToggleBtn" class="active">Mod: Dinamik Değişim</button>
        <button id="rotToggleBtn" class="active">Oto-Dönüş</button>
      </div>
    </div>
    <canvas id="brainCanvas"></canvas>
    <div id="brainLabelsLayer"></div>
  </div>

  <div class="sidebar">
    <div class="stat-row">
      <div class="stat-box">
        <div class="lbl">Adım / Toplam</div>
        <div class="val" id="stepCounter">0 / 0</div>
      </div>
      <div class="stat-box">
        <div class="lbl">XGBoost Mesafe (h)</div>
        <div class="val" id="hPredVal">—</div>
      </div>
    </div>

    <div>
      <div class="sec-title" style="margin-bottom:8px;">Aktif Beyin Bölgeleri (Bölge Bazlı Ölçek)</div>
      <div id="regionBars"></div>
    </div>

    <div>
      <div class="sec-title" style="margin-bottom:6px;">En Aktif Readout Nöronları</div>
      <table class="neurons">
        <thead><tr><th>Nöron Tipi</th><th>bodyId</th><th>Aktiv.</th></tr></thead>
        <tbody id="topNeuronsBody"></tbody>
      </table>
    </div>

    <div>
      <div class="sec-title" style="margin-bottom:6px;">Çözüm Hamleleri (Tıklanabilir)</div>
      <div class="move-strip" id="moveStrip"></div>
    </div>
  </div>
</div>

<footer>
  <button id="prevBtn">&#9664; Geri</button>
  <button class="primary" id="playBtn">&#9654; Oynat</button>
  <button id="nextBtn">İleri &#9654;</button>
  <input type="range" id="scrubber" min="0" max="0" value="0" />
  <div class="speed-wrap">
    <span>Hız:</span>
    <input type="range" id="speedSlider" min="1" max="10" value="4" style="width:90px;" />
    <span id="speedLbl">4.0 h/sn</span>
  </div>
</footer>

<script>
function attachOrbit(canvas, camera, initTheta, initPhi, initR) {
  const ctrl = { theta: initTheta, phi: initPhi, radius: initR, autoRotate: false, dragging: false, lx: 0, ly: 0 };
  function updateCam() {
    const sinPhi = Math.sin(ctrl.phi);
    camera.position.set(
      ctrl.radius * sinPhi * Math.sin(ctrl.theta),
      ctrl.radius * Math.cos(ctrl.phi),
      ctrl.radius * sinPhi * Math.cos(ctrl.theta)
    );
    camera.lookAt(0, 0, 0);
  }
  canvas.addEventListener("pointerdown", e => { ctrl.dragging = true; ctrl.lx = e.clientX; ctrl.ly = e.clientY; });
  window.addEventListener("pointerup", () => { ctrl.dragging = false; });
  window.addEventListener("pointermove", e => {
    if (!ctrl.dragging) return;
    ctrl.theta -= (e.clientX - ctrl.lx) * 0.008;
    ctrl.phi = Math.max(0.15, Math.min(Math.PI - 0.15, ctrl.phi - (e.clientY - ctrl.ly) * 0.008));
    ctrl.lx = e.clientX; ctrl.ly = e.clientY;
    updateCam();
  });
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    ctrl.radius = Math.max(3.2, Math.min(13.0, ctrl.radius + e.deltaY * 0.004));
    updateCam();
  }, { passive: false });
  updateCam();
  ctrl.update = updateCam;
  return ctrl;
}

function decodeB64Uint8(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

const STICKER_COLORS = [0xffd500, 0xf8fafc, 0x009e60, 0x0051ba, 0xc41e3a, 0xff5800];
const MOVE_ANIM = [
  { axis: "y", layer:  1, angle: -Math.PI / 2 },
  { axis: "y", layer:  1, angle:  Math.PI / 2 },
  { axis: "y", layer: -1, angle:  Math.PI / 2 },
  { axis: "y", layer: -1, angle: -Math.PI / 2 },
  { axis: "z", layer:  1, angle: -Math.PI / 2 },
  { axis: "z", layer:  1, angle:  Math.PI / 2 },
  { axis: "z", layer: -1, angle:  Math.PI / 2 },
  { axis: "z", layer: -1, angle: -Math.PI / 2 },
  { axis: "x", layer: -1, angle:  Math.PI / 2 },
  { axis: "x", layer: -1, angle: -Math.PI / 2 },
  { axis: "x", layer:  1, angle: -Math.PI / 2 },
  { axis: "x", layer:  1, angle:  Math.PI / 2 },
];

const cubeCanvas = document.getElementById("cubeCanvas");
const cubeRenderer = new THREE.WebGLRenderer({ canvas: cubeCanvas, antialias: true });
cubeRenderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
const cubeScene = new THREE.Scene();
cubeScene.background = new THREE.Color(0x050811);
const cubeCam = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
const cubeOrbit = attachOrbit(cubeCanvas, cubeCam, 0.68, 1.05, 6.8);

cubeScene.add(new THREE.AmbientLight(0xffffff, 0.72));
const dirL1 = new THREE.DirectionalLight(0xffffff, 0.65); dirL1.position.set(5, 8, 6); cubeScene.add(dirL1);
const dirL2 = new THREE.DirectionalLight(0x93c5fd, 0.35); dirL2.position.set(-6, -4, -5); cubeScene.add(dirL2);

const cubeRoot = new THREE.Group();
const pivotGroup = new THREE.Group();
cubeScene.add(cubeRoot);
cubeRoot.add(pivotGroup);

const cubies = [];
const cubieMap = {};
const stickerMeshes = new Array(54);
const bodyGeo = new THREE.BoxGeometry(0.94, 0.94, 0.94);
const bodyMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.45, metalness: 0.15 });
const stGeo = new THREE.PlaneGeometry(0.82, 0.82);

for (let x = -1; x <= 1; x++) {
  for (let y = -1; y <= 1; y++) {
    for (let z = -1; z <= 1; z++) {
      const grp = new THREE.Group();
      grp.position.set(x, y, z);
      grp.userData = { gx: x, gy: y, gz: z };
      grp.add(new THREE.Mesh(bodyGeo, bodyMat));
      cubeRoot.add(grp);
      cubies.push(grp);
      cubieMap[`${x},${y},${z}`] = grp;
    }
  }
}

function addSticker(idx, x, y, z, rx, ry, ox, oy, oz) {
  const mat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.28, metalness: 0.05 });
  const mesh = new THREE.Mesh(stGeo, mat);
  mesh.position.set(ox, oy, oz);
  mesh.rotation.set(rx, ry, 0);
  cubieMap[`${x},${y},${z}`].add(mesh);
  stickerMeshes[idx] = mesh;
}

for (let r = 0; r < 3; r++) {
  for (let c = 0; c < 3; c++) {
    addSticker(0  + r*3 + c, c - 1,  1, r - 1, -Math.PI/2, 0,         0,  0.476, 0);
    addSticker(9  + r*3 + c, c - 1, -1, 1 - r,  Math.PI/2, 0,         0, -0.476, 0);
    addSticker(18 + r*3 + c, c - 1, 1 - r,  1,  0,         0,         0,  0,  0.476);
    addSticker(27 + r*3 + c, 1 - c, 1 - r, -1,  0,         Math.PI,   0,  0, -0.476);
    addSticker(36 + r*3 + c, -1,    1 - r, c - 1, 0,      -Math.PI/2,-0.476, 0, 0);
    addSticker(45 + r*3 + c,  1,    1 - r, 1 - c, 0,       Math.PI/2, 0.476, 0, 0);
  }
}

let showMask = false;
function paintCube(stateArr, maskArr) {
  const tmpCol = new THREE.Color();
  for (let i = 0; i < 54; i++) {
    tmpCol.setHex(STICKER_COLORS[stateArr[i]]);
    const isCenter = (i % 9 === 4);
    if (showMask && maskArr && !isCenter && maskArr[i] === 0) tmpCol.multiplyScalar(0.14);
    stickerMeshes[i].material.color.copy(tmpCol);
  }
}

const brainCanvas = document.getElementById("brainCanvas");
const brainRenderer = new THREE.WebGLRenderer({ canvas: brainCanvas, antialias: true });
brainRenderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
const brainScene = new THREE.Scene();
brainScene.background = new THREE.Color(0x050811);
const brainCam = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
const brainOrbit = attachOrbit(brainCanvas, brainCam, 0.4, 1.35, 7.6);
brainOrbit.autoRotate = true;

let brainGeo = null, brainPoints = null, brainLines = null, brainMeta = null;
let curActFloat = null, targetActFloat = null, edgeBaseColors = null, edgeIndices = null;
let regionCentroids = [], regionLabelEls = [], useDynamicMode = true;

function initBrainScene(meta) {
  brainMeta = meta;
  const N = meta.vis_nodes;
  const positions = new Float32Array(meta.coords);
  const colors = new Float32Array(N * 3);
  const baseSizes = new Float32Array(N);
  curActFloat = new Float32Array(N);
  targetActFloat = new Float32Array(N);

  const regColors = meta.regions.map(r => new THREE.Color(r.color));
  const sums = meta.regions.map(() => new THREE.Vector3());
  const cnts = meta.regions.map(() => 0);

  for (let i = 0; i < N; i++) {
    const rid = meta.node_regions[i];
    const col = regColors[rid];
    colors[i * 3] = col.r; colors[i * 3 + 1] = col.g; colors[i * 3 + 2] = col.b;
    baseSizes[i] = meta.is_readout[i] ? 1.55 : 0.92;
    sums[rid].x += positions[i * 3]; sums[rid].y += positions[i * 3 + 1]; sums[rid].z += positions[i * 3 + 2];
    cnts[rid]++;
  }

  brainGeo = new THREE.BufferGeometry();
  brainGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  brainGeo.setAttribute("aColor", new THREE.BufferAttribute(colors, 3));
  brainGeo.setAttribute("aBaseSize", new THREE.BufferAttribute(baseSizes, 1));
  brainGeo.setAttribute("aActivity", new THREE.BufferAttribute(curActFloat, 1));

  const mat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: `
      attribute vec3 aColor; attribute float aBaseSize; attribute float aActivity;
      varying vec3 vColor; varying float vAct;
      void main() {
        vColor = mix(aColor, vec3(1.0, 0.98, 0.92), aActivity * 0.65);
        vAct = aActivity;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_PointSize = aBaseSize * (5.5 + aActivity * 18.0) * (30.0 / -mv.z);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: `
      varying vec3 vColor; varying float vAct;
      void main() {
        float d = length(gl_PointCoord - vec2(0.5));
        if (d > 0.5) discard;
        float glow = pow(1.0 - d * 2.0, 1.7);
        gl_FragColor = vec4(vColor * (0.8 + vAct * 1.4), glow * (0.20 + vAct * 0.80));
      }
    `,
  });
  brainPoints = new THREE.Points(brainGeo, mat);
  brainScene.add(brainPoints);

  edgeIndices = meta.edges;
  const nE = edgeIndices.length / 2;
  const linePos = new Float32Array(nE * 6), lineCol = new Float32Array(nE * 6);
  edgeBaseColors = new Float32Array(nE * 6);
  for (let e = 0; e < nE; e++) {
    const u = edgeIndices[e * 2], v = edgeIndices[e * 2 + 1];
    for (let k = 0; k < 3; k++) {
      linePos[e * 6 + k] = positions[u * 3 + k]; linePos[e * 6 + 3 + k] = positions[v * 3 + k];
      edgeBaseColors[e * 6 + k] = colors[u * 3 + k]; edgeBaseColors[e * 6 + 3 + k] = colors[v * 3 + k];
      lineCol[e * 6 + k] = colors[u * 3 + k] * 0.14; lineCol[e * 6 + 3 + k] = colors[v * 3 + k] * 0.14;
    }
  }
  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.BufferAttribute(linePos, 3));
  lineGeo.setAttribute("color", new THREE.BufferAttribute(lineCol, 3));
  brainLines = new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({
    vertexColors: true, transparent: true, opacity: 0.48, blending: THREE.AdditiveBlending, depthWrite: false
  }));
  brainScene.add(brainLines);

  const layer = document.getElementById("brainLabelsLayer");
  layer.innerHTML = "";
  regionCentroids = []; regionLabelEls = [];
  for (let r = 0; r < 5; r++) {
    regionCentroids.push(cnts[r] > 0 ? sums[r].divideScalar(cnts[r]) : new THREE.Vector3());
    const el = document.createElement("div");
    el.className = "brain-label";
    el.style.color = meta.regions[r].color;
    el.textContent = meta.regions[r].name;
    layer.appendChild(el);
    regionLabelEls.push(el);
  }

  document.getElementById("metaBadge").textContent =
    `${meta.total_nodes.toLocaleString("tr-TR")} Nöron | ${meta.total_edges.toLocaleString("tr-TR")} Sinaps`;
  document.getElementById("brainSubtitle").textContent =
    `${meta.layout_mode} (${meta.vis_nodes.toLocaleString("tr-TR")} aktif düğüm + ${nE.toLocaleString("tr-TR")} sinaps)`;

  document.getElementById("regionBars").innerHTML = meta.regions.map(r => `
    <div class="reg-item">
      <div class="reg-head">
        <span><span class="dot" style="background:${r.color}"></span>${r.name}</span>
        <span id="regVal_${r.id}" style="font-family:monospace;color:#cbd5e1;">0%</span>
      </div>
      <div class="reg-bar-bg"><div class="reg-bar-fill" id="regBar_${r.id}" style="width:0%;background:${r.color};"></div></div>
    </div>
  `).join("");
}

function updateBrainLabels() {
  if (!brainMeta) return;
  const w = brainCanvas.clientWidth, h = brainCanvas.clientHeight;
  const v = new THREE.Vector3();
  for (let r = 0; r < regionCentroids.length; r++) {
    v.copy(regionCentroids[r]).project(brainCam);
    const el = regionLabelEls[r];
    if (v.z > 1) { el.style.opacity = "0"; continue; }
    el.style.opacity = "0.9";
    el.style.left = `${(v.x * 0.5 + 0.5) * w}px`;
    el.style.top  = `${(-v.y * 0.5 + 0.5) * h}px`;
  }
}

let solveData = null, curStep = 0, isPlaying = false, animActive = false;
let animTargetStep = 0, animStartTime = 0, animMoveDef = null, movesPerSec = 4.0, moveChips = [];
let autoNext = true, autoNextTimer = null, isFetching = false, solvedCubeCounter = 0;

function clearAutoNextTimer() {
  if (autoNextTimer !== null) {
    clearTimeout(autoNextTimer);
    autoNextTimer = null;
  }
}

function cancelCubeAnim() {
  if (!animActive) return;
  while (pivotGroup.children.length > 0) {
    const c = pivotGroup.children[0];
    cubeRoot.add(c);
    c.position.set(c.userData.gx, c.userData.gy, c.userData.gz);
    c.rotation.set(0, 0, 0);
  }
  pivotGroup.rotation.set(0, 0, 0);
  animActive = false;
}

function applyStepUI(idx) {
  if (!solveData) return;
  curStep = Math.max(0, Math.min(solveData.steps.length - 1, idx));
  const st = solveData.steps[curStep];
  paintCube(st.state, st.mask);

  document.getElementById("stageTitle").textContent = `Aşama: ${st.stage_name}`;
  document.getElementById("moveSubtitle").textContent =
    curStep === 0 ? `Karıştırma: ${solveData.scramble}` : `Hamle #${curStep}: ${st.move_str}  (Çözüm: ${solveData.solve_time} sn)`;
  document.getElementById("stepCounter").textContent = `${curStep} / ${solveData.total_moves}`;
  document.getElementById("hPredVal").textContent = curStep === solveData.total_moves ? "0.00 (Çözüldü)" : `${st.h_pred.toFixed(2)}`;
  document.getElementById("scrubber").value = curStep;

  st.regions.forEach((rv, i) => {
    const pct = useDynamicMode ? rv.dyn : rv.abs;
    document.getElementById(`regVal_${i}`).textContent = `${pct.toFixed(0)}%`;
    document.getElementById(`regBar_${i}`).style.width = `${pct}%`;
  });

  document.getElementById("topNeuronsBody").innerHTML = st.top_neurons.map(n => {
    const col = brainMeta.regions[n.region].color;
    return `<tr>
      <td><span class="dot" style="background:${col}"></span>${n.type}</td>
      <td style="color:#94a3b8">${n.bodyId}</td>
      <td style="color:#f8fafc">${n.val >= 0 ? "+" : ""}${n.val.toFixed(2)}</td>
    </tr>`;
  }).join("");

  const rawU8 = useDynamicMode ? st._dynU8 : st._absU8;
  for (let i = 0; i < rawU8.length; i++) targetActFloat[i] = rawU8[i] / 255.0;

  for (let i = 0; i < moveChips.length; i++) {
    moveChips[i].className = "m-chip" + (i + 1 < curStep ? " done" : (i + 1 === curStep ? " curr" : ""));
  }
  if (curStep > 0 && moveChips[curStep - 1]) moveChips[curStep - 1].scrollIntoView({ block: "nearest", inline: "nearest" });
}

function startStepAnimation(nextIdx) {
  if (!solveData || nextIdx <= 0 || nextIdx >= solveData.steps.length) return;
  cancelCubeAnim();
  const prevSt = solveData.steps[nextIdx - 1];
  const nextSt = solveData.steps[nextIdx];
  paintCube(prevSt.state, nextSt.mask);

  const mDef = MOVE_ANIM[nextSt.move];
  animMoveDef = mDef; animTargetStep = nextIdx; animStartTime = performance.now(); animActive = true;
  pivotGroup.rotation.set(0, 0, 0);
  for (const c of cubies) {
    const coord = mDef.axis === "x" ? c.userData.gx : (mDef.axis === "y" ? c.userData.gy : c.userData.gz);
    if (coord === mDef.layer) pivotGroup.add(c);
  }
  const rawU8 = useDynamicMode ? nextSt._dynU8 : nextSt._absU8;
  for (let i = 0; i < rawU8.length; i++) targetActFloat[i] = rawU8[i] / 255.0;
}

async function fetchSolve(scrambleStr = "") {
  if (isFetching) return;
  isFetching = true;
  clearAutoNextTimer();

  const ov = document.getElementById("overlay");
  ov.textContent = "Drosophila Tam Beyin + RTX GPU yeni küpü çözüyor...";
  ov.classList.remove("hidden");
  isPlaying = false; cancelCubeAnim();
  document.getElementById("playBtn").innerHTML = "&#9654; Oynat";

  try {
    const res = await fetch("/api/solve", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scramble: scrambleStr })
    });
    const data = await res.json();
    if (data.error) { alert(data.error); return; }

    solvedCubeCounter += 1;
    document.getElementById("cubeCountBadge").textContent = `Küp #${solvedCubeCounter}`;

    data.steps.forEach(s => { s._absU8 = decodeB64Uint8(s.abs_b64); s._dynU8 = decodeB64Uint8(s.dyn_b64); });
    solveData = data;
    document.getElementById("scrambleInput").value = data.scramble;
    document.getElementById("scrubber").max = data.total_moves;

    const strip = document.getElementById("moveStrip");
    strip.innerHTML = ""; moveChips = [];
    for (let i = 1; i < data.steps.length; i++) {
      const chip = document.createElement("span");
      chip.className = "m-chip";
      chip.textContent = data.steps[i].move_str;
      chip.title = `${i}. hamle (${data.steps[i].stage_name})`;
      chip.onclick = () => { clearAutoNextTimer(); isPlaying = false; cancelCubeAnim(); document.getElementById("playBtn").innerHTML = "&#9654; Oynat"; applyStepUI(i); };
      strip.appendChild(chip); moveChips.push(chip);
    }
    applyStepUI(0);
    isPlaying = true;
    document.getElementById("playBtn").innerHTML = "&#10074;&#10074; Duraklat";
  } catch (err) {
    alert("Sunucu hatası: " + err);
  } finally {
    isFetching = false;
    ov.classList.add("hidden");
  }
}

function resizeAll() {
  for (const [cardId, renderer, cam] of [["cubeCard", cubeRenderer, cubeCam], ["brainCard", brainRenderer, brainCam]]) {
    const el = document.getElementById(cardId);
    const w = el.clientWidth, h = el.clientHeight;
    renderer.setSize(w, h, false);
    cam.aspect = w / Math.max(1, h);
    cam.updateProjectionMatrix();
  }
}
window.addEventListener("resize", resizeAll);

let lastPlayTick = 0;
function animate(now) {
  requestAnimationFrame(animate);
  if (animActive && animMoveDef) {
    const dur = Math.max(85, 780 / movesPerSec);
    const t = Math.min(1.0, (now - animStartTime) / dur);
    const ease = t < 0.5 ? 4*t*t*t : 1 - Math.pow(-2*t + 2, 3) / 2;
    pivotGroup.rotation[animMoveDef.axis] = animMoveDef.angle * ease;
    if (t >= 1.0) { const doneStep = animTargetStep; cancelCubeAnim(); applyStepUI(doneStep); lastPlayTick = now; }
  } else if (isPlaying && solveData) {
    const gap = Math.max(20, 220 / movesPerSec);
    if (now - lastPlayTick >= gap) {
      if (curStep < solveData.total_moves) {
        startStepAnimation(curStep + 1);
      } else {
        isPlaying = false;
        document.getElementById("playBtn").innerHTML = "&#9654; Oynat";
        if (autoNext && autoNextTimer === null) {
          autoNextTimer = setTimeout(() => {
            autoNextTimer = null;
            if (autoNext) fetchSolve("");
          }, 1200);
        }
      }
    }
  }

  if (brainGeo && curActFloat && targetActFloat) {
    for (let i = 0; i < curActFloat.length; i++) curActFloat[i] += (targetActFloat[i] - curActFloat[i]) * 0.22;
    brainGeo.attributes.aActivity.needsUpdate = true;
    const lineCol = brainLines.geometry.attributes.color.array;
    const nE = edgeIndices.length / 2;
    for (let e = 0; e < nE; e++) {
      const a = 0.08 + 0.55 * (curActFloat[edgeIndices[e*2]] + curActFloat[edgeIndices[e*2 + 1]]);
      const base = e * 6;
      lineCol[base] = edgeBaseColors[base] * a; lineCol[base+1] = edgeBaseColors[base+1] * a; lineCol[base+2] = edgeBaseColors[base+2] * a;
      lineCol[base+3] = edgeBaseColors[base+3] * a; lineCol[base+4] = edgeBaseColors[base+4] * a; lineCol[base+5] = edgeBaseColors[base+5] * a;
    }
    brainLines.geometry.attributes.color.needsUpdate = true;
    if (brainOrbit.autoRotate && !brainOrbit.dragging) { brainOrbit.theta += 0.0032; brainOrbit.update(); }
    updateBrainLabels();
  }
  cubeRenderer.render(cubeScene, cubeCam);
  brainRenderer.render(brainScene, brainCam);
}

document.getElementById("solveBtn").onclick = () => fetchSolve(document.getElementById("scrambleInput").value);
document.getElementById("newCubeBtn").onclick = () => fetchSolve("");
document.getElementById("autoNextBtn").onclick = e => {
  autoNext = !autoNext;
  e.target.textContent = autoNext ? "Sürekli: AÇIK" : "Sürekli: KAPALI";
  e.target.classList.toggle("active", autoNext);
  if (!autoNext) {
    clearAutoNextTimer();
  } else if (solveData && !isPlaying && curStep >= solveData.total_moves) {
    fetchSolve("");
  }
};
document.getElementById("playBtn").onclick = () => {
  if (!solveData) return;
  clearAutoNextTimer();
  if (curStep >= solveData.total_moves) applyStepUI(0);
  isPlaying = !isPlaying;
  document.getElementById("playBtn").innerHTML = isPlaying ? "&#10074;&#10074; Duraklat" : "&#9654; Oynat";
};
document.getElementById("nextBtn").onclick = () => {
  clearAutoNextTimer();
  isPlaying = false; document.getElementById("playBtn").innerHTML = "&#9654; Oynat";
  if (solveData && curStep < solveData.total_moves) startStepAnimation(curStep + 1);
};
document.getElementById("prevBtn").onclick = () => {
  clearAutoNextTimer();
  isPlaying = false; cancelCubeAnim(); document.getElementById("playBtn").innerHTML = "&#9654; Oynat";
  if (solveData && curStep > 0) applyStepUI(curStep - 1);
};
document.getElementById("scrubber").oninput = e => {
  clearAutoNextTimer();
  isPlaying = false; cancelCubeAnim(); document.getElementById("playBtn").innerHTML = "&#9654; Oynat";
  applyStepUI(parseInt(e.target.value, 10));
};
document.getElementById("speedSlider").oninput = e => {
  movesPerSec = parseFloat(e.target.value);
  document.getElementById("speedLbl").textContent = `${movesPerSec.toFixed(1)} h/sn`;
};
document.getElementById("modeToggleBtn").onclick = e => {
  useDynamicMode = !useDynamicMode;
  e.target.textContent = useDynamicMode ? "Mod: Dinamik Değişim" : "Mod: Mutlak Aktivasyon";
  e.target.classList.toggle("active", useDynamicMode);
  applyStepUI(curStep);
};
document.getElementById("rotToggleBtn").onclick = e => {
  brainOrbit.autoRotate = !brainOrbit.autoRotate;
  e.target.classList.toggle("active", brainOrbit.autoRotate);
};
document.getElementById("maskToggleBtn").onclick = e => {
  showMask = !showMask;
  e.target.textContent = showMask ? "Dikkat Maskesi: AÇIK" : "Dikkat Maskesi: KAPALI";
  e.target.classList.toggle("active", showMask);
  applyStepUI(curStep);
};
window.addEventListener("keydown", e => {
  if (document.activeElement.tagName === "INPUT") return;
  if (e.code === "Space") { e.preventDefault(); document.getElementById("playBtn").click(); }
  else if (e.code === "ArrowRight") document.getElementById("nextBtn").click();
  else if (e.code === "ArrowLeft") document.getElementById("prevBtn").click();
});

(async function boot() {
  resizeAll();
  requestAnimationFrame(animate);
  const res = await fetch("/api/brain");
  const meta = await res.json();
  initBrainScene(meta);
  await fetchSolve("");
})();
</script>
</body>
</html>
"""

def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    return str(obj)

class PersistentHTTPServer(HTTPServer):
    """Tek iş parçacıklı (CUDA/XGBoost güvenli) ve kesintisiz HTTP sunucusu."""
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        import sys
        _, exc_val, _ = sys.exc_info()
        if isinstance(exc_val, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        print("\n[Sunucu Hatası]:")
        traceback.print_exc()

def start_visualizer_server():
    print("\n3D Drosophila beyin haritası hazırlanıyor...")
    region_ids = np.full(n_nodes, 5, dtype=np.int32)
    type_series = pd.Series(idx_to_type)
    region_ids[type_series.str.contains(r"^LC|^LPLC|VPN|^Tm|^Me|^Lo|^Mi|^T4|^T5", case=False, regex=True).values] = 0
    region_ids[type_series.str.contains(r"ORN|PN$|PN_|^vPN|^mALT|^lLN|^vLN", case=False, regex=True).values] = 1
    region_ids[type_series.str.contains(r"^KC|^MBON|^MBIN|^PAM|^PPL|^APL", case=False, regex=True).values] = 2
    region_ids[type_series.str.contains(r"^PFL|^EPG|^PEN|^PEG|^Delta|^hDelta|^vDelta|^FB|^EB|^PB|^NO|^FC|^FR", case=False, regex=True).values] = 3
    region_ids[type_series.str.contains(r"^DN", case=False, regex=True).values] = 4
    region_masks = [(region_ids == r["id"]) for r in REGION_DEFS]

    rng = np.random.default_rng(7)
    coords = np.zeros((n_nodes, 3), dtype=np.float32)
    has_soma = np.zeros(n_nodes, dtype=bool)
    if "somaLocation" in sub_neurons.columns:
        num_re = re.compile(r"[-+]?\d*\.?\d+")
        for idx_v, s_val in zip(sub_neurons["idx"].values, sub_neurons["somaLocation"].values):
            if isinstance(s_val, str):
                nums = num_re.findall(s_val)
                if len(nums) >= 3:
                    coords[idx_v] = [float(nums[0]), float(nums[1]), float(nums[2])]
                    has_soma[idx_v] = True

    if has_soma.sum() > n_nodes * 0.5:
        valid = coords[has_soma]
        center = np.median(valid, axis=0)
        scale = np.percentile(np.linalg.norm(valid - center, axis=1), 95) + 1e-6
        coords[has_soma] = (valid - center) / scale * 2.8
        W_sym = (W_csr + W_csr.T).tocsr()
        row_sum = np.asarray(W_sym.sum(axis=1)).ravel() + 1e-6
        for _ in range(4):
            missing = ~has_soma
            if not np.any(missing):
                break
            coords[missing] = ((W_sym @ coords) / row_sum[:, None])[missing]
        coords[~has_soma] += rng.normal(0, 0.08, size=(int((~has_soma).sum()), 3)).astype(np.float32)
        layout_mode = "Gerçek Hemibrain Soma 3D"
    else:
        radii = [0.72, 0.62, 0.80, 0.58, 0.55, 1.35]
        for r in REGION_DEFS:
            rid = r["id"]
            mask = (region_ids == rid)
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            u = rng.normal(0, 1, size=(cnt, 3)).astype(np.float32)
            u /= (np.linalg.norm(u, axis=1, keepdims=True) + 1e-6)
            rad = (rng.random(cnt) ** (1.0 / 3.0)).astype(np.float32) * radii[rid]
            pts = u * rad[:, None]
            if rid == 2:
                pts[:, 0] *= 1.35
                pts[:, 1] *= 0.85
            elif rid == 0:
                pts[:, 1] *= 1.45
            coords[mask] = np.array(r["anchor"], dtype=np.float32) + pts

        W_sym = (W_csr + W_csr.T).tocsr()
        row_sum = np.asarray(W_sym.sum(axis=1)).ravel() + 1e-6
        inter_mask = (region_ids == 5)
        for _ in range(3):
            smoothed = (W_sym @ coords) / row_sum[:, None]
            coords[inter_mask] = 0.45 * coords[inter_mask] + 0.55 * smoothed[inter_mask]
            coords[~inter_mask] = 0.82 * coords[~inter_mask] + 0.18 * smoothed[~inter_mask]
        coords -= coords.mean(axis=0)
        max_r = np.percentile(np.linalg.norm(coords, axis=1), 98) + 1e-6
        coords = (coords / max_r) * 3.1
        layout_mode = "Biyolojik Lob + Konnektom Topolojisi"

    selected_set = set(output_idx_cpu.tolist())
    quotas = {0: 650, 1: 450, 2: 800, 3: 550, 4: 350, 5: 1000}
    for rid, q in quotas.items():
        r_nodes = np.where(region_ids == rid)[0]
        r_sorted = r_nodes[np.argsort(degrees[r_nodes])[::-1]]
        for nid in r_sorted[:q]:
            selected_set.add(int(nid))
            if len(selected_set) >= VIS_NEURON_TARGET + 200:
                break

    vis_node_idx = np.array(sorted(selected_set), dtype=np.int64)
    vis_global_to_local = {int(g): i for i, g in enumerate(vis_node_idx)}
    readout_set = set(output_idx_cpu.tolist())
    vis_is_readout = [1 if int(g) in readout_set else 0 for g in vis_node_idx]
    vis_reg_ids = region_ids[vis_node_idx]

    both_vis = np.where(np.isin(src_idx, vis_node_idx) & np.isin(dst_idx, vis_node_idx))[0]
    top_e_order = both_vis[np.argsort(raw_weights[both_vis])[::-1][:VIS_EDGE_TARGET]]
    vis_edges_flat = []
    for ei in top_e_order:
        u_loc = vis_global_to_local[int(src_idx[ei])]
        v_loc = vis_global_to_local[int(dst_idx[ei])]
        if u_loc != v_loc:
            vis_edges_flat.append(u_loc)
            vis_edges_flat.append(v_loc)

    brain_geometry_json = json.dumps({
        "layout_mode": layout_mode,
        "total_nodes": int(n_nodes),
        "total_edges": int(W_csr.nnz),
        "vis_nodes": int(len(vis_node_idx)),
        "regions": REGION_DEFS,
        "coords": np.round(coords[vis_node_idx], 3).ravel().tolist(),
        "node_regions": vis_reg_ids.tolist(),
        "is_readout": vis_is_readout,
        "edges": vis_edges_flat,
    }, default=_json_default).encode("utf-8")

    def solve_and_record_telemetry(scramble_text=None):
        t_start = time.perf_counter()
        if scramble_text and scramble_text.strip():
            scr_moves = cube.parse_scramble(scramble_text)
            start_state = cube.apply_seq(cube.solved, scr_moves)
        else:
            start_state, scr_moves = cube.scramble(20, np.random.default_rng())

        stage_passes = [
            [(1.20, 8000), (1.80, 14000)],
            [(1.50, 8000), (1.95, 18000)],
            [(1.50, 8000), (1.95, 18000)],
            [(1.50, 8000), (1.95, 18000)],
            [(1.50, 8000), (1.95, 18000)],
        ]
        ll_passes = [(1.25, 12000), (1.65, 18000)]

        state = start_state.copy()
        step_records = [(state.copy(), cube.mask_for_stage(state, 0), 0, None)]

        for s_id in range(5):
            moves = None
            for w, budget in stage_passes[s_id]:
                moves = solve_masked_stage_bwas(cube, state, s_id, boosters[s_id], weight=w, max_expansions=budget)
                if moves is not None:
                    break
            if moves is None:
                return {"error": f"{STAGE_DISPLAY_NAMES[s_id]} aşamasında çözüm bulunamadı."}
            moves = simplify_moves(moves)
            for m in moves:
                state = cube.apply_move(state, m)
                step_records.append((state.copy(), cube.mask_for_stage(state, s_id), s_id, int(m)))

        ll_moves = None
        for w, budget in ll_passes:
            ll_moves = solve_ll_qtm_bwas(cube, state, boosters[5], weight=w, max_expansions=budget)
            if ll_moves is not None:
                break
        if ll_moves is None:
            return {"error": "Son Katman aşamasında çözüm bulunamadı."}
        for m in ll_moves:
            state = cube.apply_move(state, m)
            step_records.append((state.copy(), cube.mask_for_stage(state, 5), 5, int(m)))

        masked_nc_all = np.array([rec[1][cube.non_center_idx] for rec in step_records], dtype=np.int8)
        full_X = _reservoir_full_forward(masked_nc_all)
        h_preds = [
            float(boosters[rec[2]].inplace_predict(full_X[t_i:t_i+1, output_idx_cpu])[0])
            for t_i, rec in enumerate(step_records)
        ]

        abs_X = np.abs(full_X)
        diff_X = np.abs(full_X - full_X.mean(axis=0, keepdims=True))

        # Her biyolojik bölgeyi kendi dinamik aralığına göre normalize et
        reg_abs_scales = np.ones(len(REGION_DEFS), dtype=np.float32)
        reg_dyn_scales = np.ones(len(REGION_DEFS), dtype=np.float32)
        for r_i, rm in enumerate(region_masks):
            if rm.any():
                reg_abs_scales[r_i] = float(np.percentile(abs_X[:, rm], 98.5)) + 1e-6
                reg_dyn_scales[r_i] = float(np.percentile(diff_X[:, rm], 98.5)) + 1e-6

        vis_abs_denom = reg_abs_scales[vis_reg_ids]
        vis_dyn_denom = reg_dyn_scales[vis_reg_ids]

        steps_json = []
        for t_i, (st_arr, m_arr, s_id, m_idx) in enumerate(step_records):
            reg_stats = [
                {
                    "abs": round(min(100.0, float(abs_X[t_i, rm].mean()) / (float(reg_abs_scales[r_i]) * 0.55) * 100.0), 1) if rm.any() else 0.0,
                    "dyn": round(min(100.0, float(diff_X[t_i, rm].mean()) / (float(reg_dyn_scales[r_i]) * 0.55) * 100.0), 1) if rm.any() else 0.0,
                }
                for r_i, rm in enumerate(region_masks)
            ]
            ro_vals = full_X[t_i, output_idx_cpu]
            ro_dyn = diff_X[t_i, output_idx_cpu]
            top_neurons = []
            for loc in np.argsort(np.abs(ro_vals))[::-1][:8]:
                g_idx = int(output_idx_cpu[loc])
                top_neurons.append({
                    "bodyId": int(idx_to_body[g_idx]),
                    "type": str(idx_to_type[g_idx]),
                    "region": int(region_ids[g_idx]),
                    "val": round(float(ro_vals[loc]), 3),
                    "dyn": round(float(ro_dyn[loc]), 3),
                })

            vis_abs_u8 = np.clip((abs_X[t_i, vis_node_idx] / vis_abs_denom) * 255.0, 0, 255).astype(np.uint8)
            vis_dyn_u8 = np.clip((diff_X[t_i, vis_node_idx] / vis_dyn_denom) * 255.0, 0, 255).astype(np.uint8)
            steps_json.append({
                "move": int(m_idx) if m_idx is not None else None,
                "move_str": cube.MOVES[m_idx] if m_idx is not None else "BAŞLANGIÇ",
                "stage_id": int(s_id),
                "stage_name": STAGE_DISPLAY_NAMES[s_id],
                "h_pred": round(max(0.0, float(h_preds[t_i])), 2),
                "state": st_arr.tolist(),
                "mask": [1 if int(v) >= 0 else 0 for v in m_arr.tolist()],
                "regions": reg_stats,
                "top_neurons": top_neurons,
                "abs_b64": base64.b64encode(vis_abs_u8.tobytes()).decode("ascii"),
                "dyn_b64": base64.b64encode(vis_dyn_u8.tobytes()).decode("ascii"),
            })

        return {
            "scramble": " ".join(cube.MOVES[m] for m in scr_moves),
            "solve_time": round(float(time.perf_counter() - t_start), 2),
            "total_moves": int(len(step_records) - 1),
            "steps": steps_json,
        }

    class VisualizerHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send(self, code, content_type, body_bytes):
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body_bytes)))
                self.end_headers()
                self.wfile.write(body_bytes)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                self._send(200, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8"))
            elif self.path == "/api/brain":
                self._send(200, "application/json", brain_geometry_json)
            else:
                self._send(404, "text/plain", b"Not Found")

        def do_POST(self):
            if self.path == "/api/solve":
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                    payload = json.loads(raw)
                    result = solve_and_record_telemetry(payload.get("scramble", ""))
                    body = json.dumps(result, allow_nan=False, default=_json_default).encode("utf-8")
                except Exception as exc:
                    traceback.print_exc()
                    body = json.dumps({"error": str(exc)}).encode("utf-8")
                self._send(200, "application/json", body)
            else:
                self._send(404, "text/plain", b"Not Found")

    # Boş port bul ve kesintisiz tek-iş-parçacıklı sunucuyu başlat
    server = None
    active_port = PORT
    for candidate_port in range(PORT, PORT + 10):
        try:
            server = PersistentHTTPServer(("127.0.0.1", candidate_port), VisualizerHandler)
            active_port = candidate_port
            break
        except OSError:
            continue
    if server is None:
        raise RuntimeError(f"{PORT}-{PORT+9} arasındaki tüm portlar kullanımda.")

    url = f"http://127.0.0.1:{active_port}"
    print(f"3D Yerleşim: {layout_mode} | WebGL Nöron: {len(vis_node_idx):,} | Sinaps: {len(vis_edges_flat)//2:,}")
    print(f"3D Görselleştirici hazır -> {url}")
    print("Sunucu siz kapatana kadar açık kalır (Kapatmak için terminalde Ctrl+C).")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        while True:
            try:
                server.serve_forever(poll_interval=0.5)
                break
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                print(f"[Uyarı] Geçici sunucu hatası atlatıldı, çalışmaya devam ediliyor: {exc}")
    except KeyboardInterrupt:
        print("\nSunucu kullanıcı tarafından kapatıldı.")
    finally:
        server.server_close()

# ==========================================
# 10. Çalıştırma Modu Seçimi
# ==========================================
print("\nNe yapmak istersiniz?")
print("  1) Terminal testi (20 / 100 küp)")
print("  2) 3D Görselleştirici sunucusunu başlat (tarayıcıda aç)")
print("  3) Önce terminal testi, ardından 3D Görselleştirici")
mode_choice = input("Seçiminiz [1/2/3, varsayılan: 2]: ").strip()

if mode_choice == "1":
    run_terminal_benchmark()
elif mode_choice == "3":
    run_terminal_benchmark()
    start_visualizer_server()
else:
    start_visualizer_server()
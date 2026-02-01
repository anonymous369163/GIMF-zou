
import os, sys, math, heapq
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_POMO = '/home/yuepeng/code2/MMDM/GIMF-S/GIMF-P/MOTSP/POMO'
sys.path.insert(0, REPO_POMO)
from simple_pairwise_model import SatDinoCostMapModel

# CKPT = '/home/yuepeng/code2/MMDM/GIMF-S/GIMF-P/MOTSP/POMO/runs_compare/20260201_202707/best.pt'
CKPT = '/home/yuepeng/code2/MMDM/GIMF-S/GIMF-P/MOTSP/POMO/runs_costmap/20260201_213610/best.pt'

SEEN_DIR = '/home/yuepeng/code2/MMDM/GIMF-S/MMDataset/Gen_dataset_V2/Gen_dataset/19.940688_110.276704/00_20.021516_110.190699_3000.0'
UNSEEN_DIR = '/home/yuepeng/code2/MMDM/GIMF-S/MMDataset/Gen_dataset_V2/Gen_dataset/38.484236_106.226103/09_38.457282_106.191675_3000.0'

DEVICE = torch.device('cpu')


def load_roadnet_cost(path_png: str) -> np.ndarray:
    img = Image.open(path_png)
    arr = np.array(img, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[-1] >= 3:
            arr = arr[..., :3].max(axis=-1)
        else:
            arr = arr[..., 0]
    if arr.max() > 1.0:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    cost = 1.0 - arr
    return cost

def find_file_by_prefix(folder: str, prefix: str, suffix: str):
    for fn in os.listdir(folder):
        if fn.startswith(prefix) and fn.endswith(suffix):
            return os.path.join(folder, fn)
    raise FileNotFoundError(f'not found: {prefix}*{suffix} in {folder}')


def coords_to_rc(coords_norm: np.ndarray, H: int, W: int) -> list[tuple[int,int]]:
    # coords_norm: (N,2) in [0,1], assume (y,x)
    y = np.clip(coords_norm[:, 0], 0.0, 1.0)
    x = np.clip(coords_norm[:, 1], 0.0, 1.0)
    r = np.clip(np.round(y * (H - 1)).astype(np.int32), 0, H-1)
    c = np.clip(np.round(x * (W - 1)).astype(np.int32), 0, W-1)
    return list(map(tuple, np.stack([r, c], axis=1)))


def dijkstra_all_targets(cost: np.ndarray, src_rc: tuple[int,int], targets_rc: list[tuple[int,int]], alpha: float = 5.0) -> dict[tuple[int,int], float]:
    H, W = cost.shape
    sr, sc = src_rc
    targets = set(targets_rc)
    out = {}
    if (sr, sc) in targets:
        out[(sr, sc)] = 0.0
        targets.remove((sr, sc))
        if not targets:
            return out

    inf = float('inf')
    dist = np.full((H, W), inf, dtype=np.float32)
    dist[sr, sc] = 0.0
    pq = [(0.0, sr, sc)]

    nbrs = [(-1,0,1.0),(1,0,1.0),(0,-1,1.0),(0,1,1.0),(-1,-1,math.sqrt(2)),(-1,1,math.sqrt(2)),(1,-1,math.sqrt(2)),(1,1,math.sqrt(2))]

    while pq and targets:
        d, r, c = heapq.heappop(pq)
        if d != dist[r, c]:
            continue
        if (r, c) in targets:
            out[(r, c)] = float(d)
            targets.remove((r, c))
            if not targets:
                break
        for dr, dc, base in nbrs:
            rr = r + dr
            cc = c + dc
            if rr < 0 or rr >= H or cc < 0 or cc >= W:
                continue
            w = base * (1.0 + alpha * float(cost[rr, cc]))
            nd = d + w
            if nd < dist[rr, cc]:
                dist[rr, cc] = nd
                heapq.heappush(pq, (nd, rr, cc))
    return out


def resize_cost(cost: np.ndarray, size: int) -> np.ndarray:
    t = torch.from_numpy(cost).float().unsqueeze(0).unsqueeze(0)
    out = F.interpolate(t, size=(size, size), mode='bilinear', align_corners=False)
    return out.squeeze(0).squeeze(0).numpy()


def build_edge_list(eu_mat: np.ndarray, road_mat: np.ndarray):
    edges = []
    for i in range(eu_mat.shape[0]):
        for j in range(i+1, eu_mat.shape[1]):
            eu = float(eu_mat[i, j])
            rd = float(road_mat[i, j])
            det = rd / max(eu, 1e-6)
            logdet = math.log(max(det, 1e-8))
            edges.append((i, j, eu, logdet))
    return edges


def sample_edge_pairs(edges, num_pairs: int, epsilon: float, min_detour_diff: float, rng: np.random.Generator):
    # edges: list[(i,j,eu,logdet)]
    E = len(edges)
    eu_arr = np.array([e[2] for e in edges], dtype=np.float32)
    logdet_arr = np.array([e[3] for e in edges], dtype=np.float32)

    pairs = []
    tries = 0
    max_tries = num_pairs * 200
    while len(pairs) < num_pairs and tries < max_tries:
        tries += 1
        a = int(rng.integers(0, E))
        eu_a = eu_arr[a]
        log_a = logdet_arr[a]
        # candidate edges with similar eu and enough detour diff
        mask = (np.abs(eu_arr - eu_a) < epsilon) & (np.abs(logdet_arr - log_a) > min_detour_diff)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            continue
        b = int(rng.choice(idx))
        if b == a:
            continue
        pairs.append((a, b))
    return pairs


def compute_nodepair_dist(cost_grid: np.ndarray, node_rcs: list[tuple[int,int]], alpha: float) -> np.ndarray:
    n = len(node_rcs)
    out = np.full((n, n), np.inf, dtype=np.float32)
    for s in range(n):
        src = node_rcs[s]
        targets = [node_rcs[t] for t in range(n) if t != s]
        got = dijkstra_all_targets(cost_grid, src, targets, alpha=alpha)
        out[s, s] = 0.0
        for t in range(n):
            if t == s:
                continue
            out[s, t] = float(got.get(node_rcs[t], float('inf')))
    # symmetrize
    out = np.minimum(out, out.T)
    return out


def compare_acc_from_road_dist(eu_mat: np.ndarray, road_dist_pred: np.ndarray, edge_pairs, edges):
    # edges contain gt logdet for labels; but for prediction we use pred detour based on pred road distance + eu
    correct = 0
    total = 0
    for a, b in edge_pairs:
        i1, j1, eu1, logdet_gt1 = edges[a]
        i2, j2, eu2, logdet_gt2 = edges[b]
        y = 1 if (logdet_gt1 > logdet_gt2) else 0

        rd1 = float(road_dist_pred[i1, j1])
        rd2 = float(road_dist_pred[i2, j2])
        # handle inf
        if not np.isfinite(rd1):
            rd1 = 1e9
        if not np.isfinite(rd2):
            rd2 = 1e9
        det1 = rd1 / max(float(eu1), 1e-6)
        det2 = rd2 / max(float(eu2), 1e-6)
        yhat = 1 if (det1 > det2) else 0
        correct += int(yhat == y)
        total += 1
    return correct / max(total, 1)


def _strip_module_prefix(state_dict: dict) -> dict:
    if not state_dict:
        return state_dict
    # DDP checkpoints may have "module." prefix
    if any(k.startswith('module.') for k in state_dict.keys()):
        return {k[len('module.'):]: v for k, v in state_dict.items()}
    return state_dict


def load_costmap_model(ckpt_path: str) -> SatDinoCostMapModel:
    """
    Load a cost-map-only checkpoint safely.

    We keep strict=False for compatibility, but we validate that seg_head weights are present.
    """
    model = SatDinoCostMapModel(
        satdino_dim=384,
        use_instance_norm=True,
        seg_out_size=None,  # return seg_logits_14, we upsample manually in this script
    ).to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    state = _strip_module_prefix(state)

    if ('seg_head.weight' not in state) and ('seg_head.bias' not in state):
        raise RuntimeError(
            f'Checkpoint does not contain cost-map head weights (seg_head.*). ckpt={ckpt_path}'
        )
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


# Load model
model = load_costmap_model(CKPT)

@torch.no_grad()
def predict_cost14(satdino_fmap_npy: str) -> np.ndarray:
    fmap = np.load(satdino_fmap_npy).astype(np.float32)
    x = torch.from_numpy(fmap).unsqueeze(0).to(DEVICE)
    out = model(x)
    logits14 = out.get('seg_logits_14', None)
    if logits14 is None:
        raise RuntimeError("Model output missing 'seg_logits_14'")
    prob = torch.sigmoid(logits14).squeeze(0).squeeze(0).cpu().numpy()
    return prob


def eval_compare(map_dir: str, tag: str, case_count: int = 3, grid_size: int = 64, alpha: float = 5.0,
                 epsilon: float = 0.05, min_detour_diff: float = 0.15, num_edge_pairs: int = 400):
    npz_p20 = find_file_by_prefix(map_dir, 'distance_dataset_all_', '_p20.npz')
    road_png = find_file_by_prefix(map_dir, 'roadnet_', '.png')
    fmap_npy = find_file_by_prefix(map_dir, 'satdino_fmap_', '.npy')

    d = np.load(npz_p20, allow_pickle=True)
    coords_all = d['matched_node_norm'].astype(np.float32)
    gt_road_all = d['undirected_dist_norm'].astype(np.float32)
    eu_all = d['euclidean_dist_norm'].astype(np.float32)

    # cost maps
    cost_pred_14 = predict_cost14(fmap_npy)
    cost_pred = resize_cost(cost_pred_14, grid_size)

    cost_gt = load_roadnet_cost(road_png)
    if cost_gt.shape != (grid_size, grid_size):
        cost_gt = resize_cost(cost_gt, grid_size)

    rng = np.random.default_rng(0)
    case_indices = rng.choice(coords_all.shape[0], size=case_count, replace=False)

    acc_eu = []
    acc_pred = []
    acc_gt = []

    for ci in case_indices:
        coords = coords_all[ci]
        gt_road = gt_road_all[ci]
        eu = eu_all[ci]

        edges = build_edge_list(eu, gt_road)
        edge_pairs = sample_edge_pairs(edges, num_pairs=num_edge_pairs, epsilon=epsilon, min_detour_diff=min_detour_diff, rng=rng)
        if len(edge_pairs) < max(50, num_edge_pairs//4):
            # too few hard pairs -> skip
            continue

        node_rcs = coords_to_rc(coords, grid_size, grid_size)

        # For Euclid baseline, road_pred == eu (so detour_pred == 1 for all edges => compare ~0.5)
        road_pred_eu = eu.copy().astype(np.float32)

        road_pred_cost = compute_nodepair_dist(cost_pred, node_rcs, alpha=alpha)
        road_gt_cost = compute_nodepair_dist(cost_gt, node_rcs, alpha=alpha)

        acc_eu.append(compare_acc_from_road_dist(eu, road_pred_eu, edge_pairs, edges))
        acc_pred.append(compare_acc_from_road_dist(eu, road_pred_cost, edge_pairs, edges))
        acc_gt.append(compare_acc_from_road_dist(eu, road_gt_cost, edge_pairs, edges))

    def mean(x):
        return float(np.mean(x)) if x else float('nan')

    print(f'[{tag}] grid={grid_size} alpha={alpha} cases_used={len(acc_pred)}/{case_count} edgepair={num_edge_pairs} eps={epsilon} mindiff={min_detour_diff}')
    print(f'  compare_acc(EU baseline): {mean(acc_eu):.3f}')
    print(f'  compare_acc(PredCostDijkstra): {mean(acc_pred):.3f}')
    print(f'  compare_acc(GTRoadnetDijkstra): {mean(acc_gt):.3f}')

print('--- compare-task evaluation (hard pairs) ---')
# Use smaller grid for speed; this directly answers whether cost-map helps the compare task.
eval_compare(SEEN_DIR, 'SEEN', case_count=3, grid_size=64, alpha=5.0, epsilon=0.05, min_detour_diff=0.15, num_edge_pairs=400)
eval_compare(UNSEEN_DIR, 'UNSEEN', case_count=3, grid_size=64, alpha=5.0, epsilon=0.05, min_detour_diff=0.15, num_edge_pairs=400)
import igl
import numpy as np
import math
import scipy as sp
from scipy.spatial import cKDTree

def find_closest_point_on_surface(P, V, F):
    """
    Given a number of points find their closest points on the surface of the V,F mesh

    Args:
        P: #P by 3, where every row is a point coordinate
        V: #V by 3 mesh vertices
        F: #F by 3 mesh triangles indices
    Returns:
        sqrD #P smallest squared distances
        I #P primitive indices corresponding to smallest distances
        C #P by 3 closest points
        B #P by 3 of the barycentric coordinates of the closest point
    """
    
    sqrD,I,C = igl.point_mesh_squared_distance(P, V, F)

    F_closest = F[I,:]
    V1 = V[F_closest[:,0],:]
    V2 = V[F_closest[:,1],:]
    V3 = V[F_closest[:,2],:]

    B = igl.barycentric_coordinates(C, V1, V2, V3)

    return sqrD,I,C,B

def interpolate_attribute_from_bary(A,B,I,F):
    """
    Interpolate per-vertex attributes A via barycentric coordinates B of the F[I,:] vertices

    Args:
        A: #V by N per-vertex attributes
        B  #B by 3 array of the barycentric coordinates of some points
        I  #B primitive indices containing the closest point
        F: #F by 3 mesh triangle indices
    Returns:
        A_out #B interpolated attributes
    """
    F_closest = F[I,:]
    a1 = A[F_closest[:,0],:]
    a2 = A[F_closest[:,1],:]
    a3 = A[F_closest[:,2],:]

    b1 = B[:,0]
    b2 = B[:,1]
    b3 = B[:,2]

    b1 = b1.reshape(-1,1)
    b2 = b2.reshape(-1,1)
    b3 = b3.reshape(-1,1)
    
    A_out = a1*b1 + a2*b2 + a3*b3

    return A_out

def normalize_vec(v):
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1e-12:
        return np.zeros_like(v)
    return v / norm


def find_matches_closest_surface(V1, F1, N1, V2, F2, N2, W1, dDISTANCE_THRESHOLD_SQRD, dANGLE_THRESHOLD_DEGREES):
    """
    For each vertex on the target mesh find a match on the source mesh.

    Args:
        V1: #V1 by 3 source mesh vertices
        F1: #F1 by 3 source mesh triangles indices
        N1: #V1 by 3 source mesh normals
        
        V2: #V2 by 3 target mesh vertices
        F2: #F2 by 3 target mesh triangles indices
        N2: #V2 by 3 target mesh normals
        
        W1: #V1 by num_bones source mesh skin weights

        dDISTANCE_THRESHOLD_SQRD: scalar distance threshold
        dANGLE_THRESHOLD_DEGREES: scalar normal threshold

    Returns:
        Matched: #V2 array of bools, where Matched[i] is True if we found a good match for vertex i on the source mesh
        W2: #V2 by num_bones, where W2[i,:] are skinning weights copied directly from source using closest point method
    """

    Matched = np.zeros(shape = (V2.shape[0]), dtype=bool)
    sqrD,I,C,B = find_closest_point_on_surface(V2,V1,F1)  # Find each target vertex's closest source-surface point, distance, face, and barycentric coordinates.
    
    # for each closest point on the source, interpolate its per-vertex attributes(skin weights and normals) 
    # using the barycentric coordinates
    W2 = interpolate_attribute_from_bary(W1,B,I,F1)
    N1_match_interpolated = interpolate_attribute_from_bary(N1,B,I,F1)
    
    # check that the closest point passes our distance and normal thresholds
    for RowIdx in range(0, V2.shape[0]):
        n1 = normalize_vec(N1_match_interpolated[RowIdx,:])
        n2 = normalize_vec(N2[RowIdx, :])
        dot = np.clip(np.dot(n1, n2), -1.0, 1.0)
        # Degenerate/isolated vertices have no meaningful normal and must not
        # become reliable closest-surface anchors.
        if np.linalg.norm(n1) < 1e-12 or np.linalg.norm(n2) < 1e-12:
            continue
        rad_angle = np.arccos(dot)
        deg_angle = math.degrees(rad_angle)
        
        # vec_to_target = V2[RowIdx, :] - C[RowIdx, :]
        # vec_to_target_norm = vec_to_target / (np.linalg.norm(vec_to_target) + 1e-8)
        
        # Check the dot product between the projected normal and displacement.
        # A negative value places the target behind the source face, common for contacting surfaces.
        # orientation_consistency = np.dot(N1_match_interpolated[RowIdx,:], vec_to_target_norm)
        # if sqrD[RowIdx] <= dDISTANCE_THRESHOLD_SQRD and deg_angle <= dANGLE_THRESHOLD_DEGREES and orientation_consistency > 0:
        if sqrD[RowIdx] <= dDISTANCE_THRESHOLD_SQRD and deg_angle <= dANGLE_THRESHOLD_DEGREES:  # Require both distance and normal-angle thresholds.
            Matched[RowIdx] = True

    return Matched, W2

def is_valid_array(sparse_matrix):
    has_invalid_numbers = np.isnan(sparse_matrix.data).any() or np.isinf(sparse_matrix.data).any()
    return not has_invalid_numbers


def normalize_weights(W):
    W = np.clip(W, 0.0, 1.0)
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums < 1e-8] = 1.0
    return W / row_sums


def nearest_neighbor_inpaint(V2, W2, Matched):
    matched_vids = np.where(Matched)[0]
    if len(matched_vids) == 0:
        return normalize_weights(W2.copy()), False

    W_fallback = W2.copy()
    unmatched_vids = np.where(~Matched)[0]
    if len(unmatched_vids) == 0:
        return normalize_weights(W_fallback), True

    tree = cKDTree(V2[matched_vids])
    _, nn_idx = tree.query(V2[unmatched_vids], k=1)
    W_fallback[unmatched_vids] = W2[matched_vids[nn_idx]]
    return normalize_weights(W_fallback), True

# def inpaint(V2, F2, W2, Matched):
#     """
#     Inpaint weights for all the vertices on the target mesh for which  we didnt 
#     find a good match on the source (i.e. Matched[i] == False).

#     Args:
#         V2: #V2 by 3 target mesh vertices
#         F2: #F2 by 3 target mesh triangles indices
#         W2: #V2 by num_bones, where W2[i,:] are skinning weights copied directly from source using closest point method
#         Matched: #V2 array of bools, where Matched[i] is True if we found a good match for vertex i on the source mesh

#     Returns:
#         W_inpainted: #V2 by num_bones, final skinning weights where we inpainted weights for all vertices i where Matched[i] == False
#         success: true if inpainting succeeded, false otherwise
#     """

#     # Compute the laplacian
#     L = 2*igl.cotmatrix(V2, F2)
#     M = igl.massmatrix(V2, F2, igl.MASSMATRIX_TYPE_VORONOI)
#     Minv = sp.sparse.diags(1 / M.diagonal())
#     m_diag = M.diagonal()
#     m_diag[m_diag <= 1e-8] = 1e-8  # Clamp to a small positive value to avoid division by zero.
#     Minv = sp.sparse.diags(1 / m_diag)

#     is_valid = is_valid_array(L)
#     if (not is_valid):
#         print("[Error] Laplacian is invalid:")

#     is_valid = is_valid_array(Minv)
#     if (not is_valid):
#         print("[Error] Mass matrix is invalid:")

#     Q = -L + L*Minv*L

#     is_valid = is_valid_array(Q)
#     if (not is_valid):
#         print("[Error] System matrix is invalid:")
    
#     # 1. Ensure Q uses CSC sparse format.
#     if not sp.sparse.isspmatrix_csc(Q):
#         Q = Q.tocsc()

#     # 2. Prepare B, with shape (num_vertices, num_bones).
#     num_bones = W2.shape[1]
#     B = np.zeros((V2.shape[0], num_bones), dtype=np.float64)

#     # 3. Prepare known indices b as int64.
#     b = np.where(Matched)[0].astype(np.int64)
    
#     # 4. Prepare known weights bc.
#     bc = W2[Matched, :].astype(np.float64)

#     # 5. Correct the dimensions of Aeq and Beq.
#     # Aeq must be a CSC matrix with shape (0, num_vertices).
#     Aeq = sp.sparse.csc_matrix((0, V2.shape[0]), dtype=np.float64)
#     # Beq must be a 2D array with shape (0, num_bones).
#     Beq = np.zeros((0, num_bones), dtype=np.float64)

#     try:
#         # 6. Call the solver; newer versions return only the result matrix.
#         W_inpainted = igl.min_quad_with_fixed(Q, B, b, bc, Aeq, Beq, True)
#         success = True
#     except Exception as e:
#         print(f"[Error] min_quad_with_fixed failed: {e}")
#         W_inpainted = W2.copy()
#         success = False

#     return W_inpainted, success

def inpaint(V2, F2, W2, Matched, return_info=False):
    info = {
        "min_quad_failed": False,
        "min_quad_error": "",
        "inpaint_method": "min_quad_with_fixed",
    }

    # 0. Check for known vertices.
    b = np.where(Matched)[0].astype(np.int64)
    if len(b) == 0:
        print("[Error] No matched vertices found. Cannot inpaint.")
        W_inpainted, success = nearest_neighbor_inpaint(V2, W2, Matched)
        info["inpaint_method"] = "nearest_neighbor_no_matches"
        return (W_inpainted, success, info) if return_info else (W_inpainted, success)
    if len(b) == V2.shape[0]:
        W_inpainted, success = normalize_weights(W2.copy()), True
        info["inpaint_method"] = "direct_match_only"
        return (W_inpainted, success, info) if return_info else (W_inpainted, success)

    # A collapsed triangle can make the entire cotangent system non-finite.
    # Filter the operator's faces only. Keep all vertex indices and render faces.
    vertices = np.asarray(V2, dtype=np.float64)
    ab = vertices[F2[:, 1]] - vertices[F2[:, 0]]
    ac = vertices[F2[:, 2]] - vertices[F2[:, 0]]
    max_edge2 = np.maximum.reduce([
        np.einsum("ij,ij->i", edge, edge) for edge in (ab, ac, ab - ac)
    ])
    twice_area = np.linalg.norm(np.cross(ab, ac), axis=1)
    usable = twice_area > np.sqrt(np.finfo(float).eps) * max_edge2
    faces = F2[usable]
    info["excluded_faces"] = int(len(F2) - len(faces))
    if len(faces) != len(F2):
        print(f"-> weight solve: excluded {len(F2) - len(faces)} degenerate faces")
    if not len(faces):
        W_inpainted, success = nearest_neighbor_inpaint(V2, W2, Matched)
        info["inpaint_method"] = "nearest_neighbor_no_faces"
        return (W_inpainted, success, info) if return_info else (W_inpainted, success)
    L = 2 * igl.cotmatrix(vertices, faces)
    M = igl.massmatrix(vertices, faces, igl.MASSMATRIX_TYPE_VORONOI)
    # Some libigl builds size the mass matrix by the largest referenced index.
    for matrix in (L, M):
        if matrix.shape[0] < len(vertices):
            matrix.resize((len(vertices), len(vertices)))

    # 1. Prevent division by zero when inverting very small mass-matrix entries.
    m_diag = M.diagonal()
    m_diag_safe = np.where(m_diag < 1e-8, 1e-8, m_diag)
    Minv = sp.sparse.diags(1.0 / m_diag_safe)

    # Validate values.
    if not is_valid_array(L) or not is_valid_array(Minv):
        print("[Error] Laplacian or Mass matrix contains NaN/Inf.")
        W_inpainted, success = nearest_neighbor_inpaint(V2, W2, Matched)
        info["inpaint_method"] = "nearest_neighbor_invalid_system"
        return (W_inpainted, success, info) if return_info else (W_inpainted, success)

    # Build the Q matrix.
    Q = -L + L @ Minv @ L

    # 2. Tikhonov regularization.
    # Add a small positive diagonal value to make Q strictly positive definite.
    Q = Q + sp.sparse.eye(Q.shape[0], format="csc") * 1e-6

    if not sp.sparse.isspmatrix_csc(Q):
        Q = Q.tocsc()

    num_bones = W2.shape[1]
    B = np.zeros((V2.shape[0], num_bones), dtype=np.float64)
    bc = W2[Matched, :].astype(np.float64)

    Aeq = sp.sparse.csc_matrix((0, V2.shape[0]), dtype=np.float64)
    Beq = np.zeros((0, num_bones), dtype=np.float64)

    try:
        # 3. Use igl's quadratic solver.
        # Some igl versions return (W_inpainted, success); others return only the matrix.
        res = igl.min_quad_with_fixed(Q, B, b, bc, Aeq, Beq, True)
        if isinstance(res, tuple):
            W_inpainted = res[0]
        else:
            W_inpainted = res

        # 4. Clamp solved weights to [0, 1] and normalize them.
        if W_inpainted.shape != W2.shape:
            raise ValueError("Unexpected skinning weight shape")
        W_inpainted = normalize_weights(W_inpainted)
        # An isolated component may have no Dirichlet anchor. Fill only those
        # rows, leaving the constrained solution on the rest of the mesh intact.
        missing = ~np.isfinite(W_inpainted).all(axis=1) | (W_inpainted.sum(axis=1) < 1e-8)
        if missing.any():
            _, idx = cKDTree(vertices[b]).query(vertices[missing])
            W_inpainted[missing] = normalize_weights(bc[idx])
        info["isolated_rows"] = int(missing.sum())
        success = True
    except Exception as e:
        print(f"[Warning] min_quad_with_fixed failed, fallback to nearest-neighbor inpaint: {e}")
        W_inpainted, success = nearest_neighbor_inpaint(V2, W2, Matched)
        info["min_quad_failed"] = True
        info["min_quad_error"] = str(e)
        info["inpaint_method"] = "nearest_neighbor_fallback"

    return (W_inpainted, success, info) if return_info else (W_inpainted, success)

def smooth(V2, F2, W2, Matched, dDISTANCE_THRESHOLD, num_smooth_iter_steps=10, smooth_alpha=0.2):
    """
    Smooth weights in the areas for which weights were inpainted and also their close neighbours.

    Args:
        V2: #V2 by 3 target mesh vertices
        F2: #F2 by 3 target mesh triangles indices
        W2: #V2 by num_bones skinning weights
        Matched: #V2 array of bools, where Matched[i] is True if we found a good match for vertex i on the source mesh
        dDISTANCE_THRESHOLD_SQRD: scalar distance threshold
        num_smooth_iter_steps: scalar number of smoothing steps
        smooth_alpha: scalar the smoothing strength

    Returns:
        W2_smoothed: #V2 by num_bones new smoothed weights
        VIDs_to_smooth: 1D array of vertex IDs for which smoothing was applied
    """

    NotMatched = ~Matched
    VIDs_to_smooth = np.array(NotMatched, copy=True)

    adj_list = igl.adjacency_list(F2)

    def get_points_within_distance(V, VID, distance=dDISTANCE_THRESHOLD):
        """
        Get all neighbours of vertex VID within dDISTANCE_THRESHOLD
        """

        queue = []
        queue.append(VID)
        while len(queue) != 0:
            vv = queue.pop()
            neigh = adj_list[vv]
            for nn in neigh:
                if ~VIDs_to_smooth[nn] and np.linalg.norm(V[VID,:]-V[nn]) < distance:
                    VIDs_to_smooth[nn] = True
                    if nn not in queue:
                        queue.append(nn)
                        

    for i in range(0, V2.shape[0]):
        if NotMatched[i]:
            get_points_within_distance(V2, i)

    W2_smoothed = np.array(W2, copy=True)
    for step_idx in range(0, num_smooth_iter_steps):
        for i in range(0, V2.shape[0]):
            if VIDs_to_smooth[i]:
                neigh = adj_list[i]
                num = len(neigh)
                weight = W2_smoothed[i,:]

                new_weight = (1-smooth_alpha)*weight
                for influence_idx in neigh:
                    weight_connected = W2_smoothed[influence_idx,:]
                    new_weight += (weight_connected / num) * smooth_alpha
                
                W2_smoothed[i,:] = new_weight

    return W2_smoothed, VIDs_to_smooth
   

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import csv
import os

def _harmonic_avg(a, b):
    if a <= 0 or b <= 0:
        # Avoid divide by 0
        return 0.0 if (a == 0 and b == 0) else (2.0 * a * b) / (a + b if (a + b) != 0 else 1e-30)
    return 2.0 * a * b / (a + b)

import numpy as np

def build_diffusion_mat(nx, ny, D, Sigma_a, dx, dy,
                        bc_left='vacuum', bc_right='vacuum',
                        bc_bottom='vacuum', bc_top='vacuum'):
    """
    - D:  (ny, nx) diffusion coefficient at cell centers
    - Sigma_a: (ny, nx) absorption per cell
    - dx: scalar or array of cell widths (length nx)
    - dy: scalar or array of cell heights (length ny)
    - bc_[direction]: 'vacuum' or 'reflective'
    """
    if np.isscalar(dx):
        dx = dx * np.ones(nx)
    if np.isscalar(dy):
        dy = dy * np.ones(ny)

    N = nx * ny
    A = np.zeros((N, N))

    def idx(i, j):
        return i + j * nx
    chi = 0.7104 # transport constant

    for j in range(ny):
        for i in range(nx):
            k = idx(i, j)

            # local cell sizes
            dx_i = dx[i]
            dy_j = dy[j]
            V_ij = dx_i * dy_j  # cell area in 2D

            # central term absorption (main diagonal)
            aC = Sigma_a[j, i] * V_ij

            # left face (i-1)
            if i > 0: # no boundary, normal treatment
                # distance between centers
                dist = 0.5 * dx[i - 1] + 0.5 * dx_i
                # harmonic average diffusion at face
                D_face = _harmonic_avg(D[j, i - 1], D[j, i])
                # face area = dy_j (in 2D)
                g = D_face * dy_j / dist
                A[k, idx(i - 1, j)] = -g
                aC += g
            else: # boundary face at left edge
                if bc_left == 'vacuum':
                    # compute face diffusion (use cell D)
                    D_face = D[j, i] if D[j, i] > 0 else 0.0
                    if D_face > 0:
                        # extrapolation distance = chi / Sigma_tr = chi * 3 * D_face
                        z_e = chi * 3.0 * D_face
                    else:
                        # degenerate; disregard extrapolation as a fallback
                        z_e = 0.0

                    # distance from cell center to extrapolated zero: half-cell + z_e
                    dist = 0.5 * dx_i + z_e
                    # face conductance uses D_face and geometric area
                    g = D_face * dy_j / dist if dist > 0 else 0.0
                    aC += g
                elif bc_left == 'reflective':
                    # do nothing
                    pass
                else:
                    raise ValueError("Unknown bc_left: " + str(bc_left))

            # right face (i+1)
            if i < nx - 1:
                dist = 0.5 * dx_i + 0.5 * dx[i + 1]
                D_face = _harmonic_avg(D[j, i], D[j, i + 1])
                g = D_face * dy_j / dist
                A[k, idx(i + 1, j)] = -g
                aC += g
            else:
                if bc_right == 'vacuum':
                    D_face = D[j, i] if D[j, i] > 0 else 0.0
                    if D_face > 0:
                        z_e = chi * 3.0 * D_face
                    else:
                        z_e = 0.0
                    dist = 0.5 * dx_i + z_e
                    g = D_face * dy_j / dist if dist > 0 else 0.0
                    aC += g
                elif bc_right == 'reflective':
                    pass
                else:
                    raise ValueError("Unknown bc_right: " + str(bc_right))

            # bottom face (j-1)
            if j > 0:
                dist = 0.5 * dy[j - 1] + 0.5 * dy_j
                D_face = _harmonic_avg(D[j - 1, i], D[j, i])
                g = D_face * dx_i / dist
                A[k, idx(i, j - 1)] = -g
                aC += g
            else:
                if bc_bottom == 'vacuum':
                    D_face = D[j, i] if D[j, i] > 0 else 0.0
                    if D_face > 0:
                        z_e = chi * 3.0 * D_face
                    else:
                        z_e = 0.0
                    dist = 0.5 * dy_j + z_e
                    g = D_face * dx_i / dist if dist > 0 else 0.0
                    aC += g
                elif bc_bottom == 'reflective':
                    pass
                else:
                    raise ValueError("Unknown bc_bottom: " + str(bc_bottom))

            # top face (j+1)
            if j < ny - 1:
                dist = 0.5 * dy_j + 0.5 * dy[j + 1]
                D_face = _harmonic_avg(D[j, i], D[j + 1, i])
                g = D_face * dx_i / dist
                A[k, idx(i, j + 1)] = -g
                aC += g
            else:
                if bc_top == 'vacuum':
                    D_face = D[j, i] if D[j, i] > 0 else 0.0
                    if D_face > 0:
                        z_e = chi * 3.0 * D_face
                    else:
                        z_e = 0.0
                    dist = 0.5 * dy_j + z_e
                    g = D_face * dx_i / dist if dist > 0 else 0.0
                    aC += g
                elif bc_top == 'reflective':
                    pass
                else:
                    raise ValueError("Unknown bc_top: " + str(bc_top))

            A[k, k] = aC

    return A

def build_source_vector(Src, dx, dy):
    ny, nx = Src.shape
    if np.isscalar(dx): dx = dx * np.ones(nx)
    if np.isscalar(dy): dy = dy * np.ones(ny)

    b = np.zeros(nx * ny)
    for j in range(ny):
        for i in range(nx):
            k = i + j * nx
            b[k] = Src[j, i] * dx[i] * dy[j]
    return b
def make_output_dir():
    """Create output directory if it doesn't exist"""
    os.makedirs('output', exist_ok=True)


def export_flux_data(phi, dx, dy, filename='flux_data.csv'):
    """
    Export flux data to CSV file.

    phi : 2D numpy array; flux distribution
    dx, dy : float or array; cell dimensions
    filename : str; output filename
    """
    make_output_dir()

    ny, nx = phi.shape
    if np.isscalar(dx): dx = dx * np.ones(nx)
    if np.isscalar(dy): dy = dy * np.ones(ny)

    x_centers = np.cumsum(dx) - dx / 2
    y_centers = np.cumsum(dy) - dy / 2

    filepath = os.path.join('output', filename)
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['x_position', 'y_position', 'flux'])

        for j in range(ny):
            for i in range(nx):
                writer.writerow([x_centers[i], y_centers[j], phi[j, i]])

    print(f"Flux data exported to {filepath}")

def plot_flux_2d(phi, dx, dy, filename='flux_2d.png', file_format='png',
                 colormap='hot', show_colorbar=True, title='Neutron Flux Distribution'):
    """
    Create 2D heatmap of flux distribution

    phi : 2D numpy array; flux distribution
    dx, dy : float or array; cell dimensions
    filename : str; output filename (NO EXTENSION)
    file_format : str; image format ('png', 'jpg', 'pdf')
    colormap : str; matplotlib colormap name (just for testing rn)
    show_colorbar : bool (whether to show colorbar)
    title : str; plot title
    """
    make_output_dir()

    ny, nx = phi.shape
    if np.isscalar(dx): dx = dx * np.ones(nx)
    if np.isscalar(dy): dy = dy * np.ones(ny)

    # actual dimensions
    x_edges = np.concatenate([[0], np.cumsum(dx)])
    y_edges = np.concatenate([[0], np.cumsum(dy)])

    fig, ax = plt.subplots(figsize=(12, 10))

    # flip phi vertically to match UI orientation (row 0 at top)
    phi_flipped = np.flipud(phi)

    im = ax.pcolormesh(x_edges, y_edges, phi_flipped, cmap=colormap, shading='flat')

    if show_colorbar:
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Neutron Flux', rotation=270, labelpad=20, fontsize=16)
        cbar.ax.tick_params(labelsize=14)

    ax.set_xlabel('X Position (cm)', fontsize=16)
    ax.set_ylabel('Y Position (cm)', fontsize=16)
    ax.set_title(title, fontsize=20)
    ax.tick_params(axis='both', labelsize=14)
    ax.set_aspect('equal')

    plt.tight_layout()

    output_file = os.path.join('output', f"{filename}.{file_format}")
    plt.savefig(output_file, format=file_format, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"2D flux plot saved to {output_file}")


def plot_flux_3d(phi, dx, dy, filename='flux_3d.png', file_format='png',
                 colormap='hot', title='Neutron Flux Distribution (3D)'):
    """
    Create 3D heatmap of flux distribution

    phi : 2D numpy array; flux distribution
    dx, dy : float or array; cell dimensions
    filename : str; output filename (NO EXTENSION)
    file_format : str; image format ('png', 'jpg', 'pdf')
    colormap : str; matplotlib colormap name (just for testing rn)
    title : str; plot title
    """
    make_output_dir()

    ny, nx = phi.shape
    if np.isscalar(dx): dx = dx * np.ones(nx)
    if np.isscalar(dy): dy = dy * np.ones(ny)

    x_centers = np.cumsum(dx) - dx / 2
    y_centers = np.cumsum(dy) - dy / 2
    X, Y = np.meshgrid(x_centers, y_centers)

    phi_flipped = np.flipud(phi)

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(X, Y, phi_flipped, cmap=colormap,
                           linewidth=0, antialiased=True, alpha=0.9)

    cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
    cbar.set_label('Neutron Flux', rotation=270, labelpad=20)

    ax.set_xlabel('X Position (cm)')
    ax.set_ylabel('Y Position (cm)')
    ax.set_zlabel('Flux')
    ax.set_title(title)

    # viewing angle
    ax.view_init(elev=30, azim=45)

    plt.tight_layout()

    output_file = os.path.join('output', f"{filename}.{file_format}")
    plt.savefig(output_file, format=file_format, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"3D flux plot saved to {output_file}")


def solve_diffusion(nx, ny, Dmat, SigA, dx, dy, Src,
                    bc_left='vacuum', bc_right='vacuum',
                    bc_bottom='vacuum', bc_top='vacuum',
                    plot_type='2d', filename='flux_output',
                    file_format='png', export_data=True,
                    colormap='hot', show_plot=False):
    """
    Solve diffusion equation with visualization and export options

    nx, ny : int; number of cells in x and y directions
    Dmat : 2D numpy array; diffusion coefficient distribution
    SigA : 2D numpy array; absorption cross-section distribution
    dx, dy : float or array; cell dimensions
    Src : 2D numpy array; source distribution
    bc_[direction] : str; boundary conditions ('vacuum' or 'reflective')
    plot_type : str; type of plot ('2d', '3d', or 'both')
    filename : str; base filename for outputs (NO EXTENSION)
    file_format : str; image format ('png', 'jpg', 'pdf')
    export_data : bool; whether to export flux data to CSV
    colormap : str; matplotlib colormap name
    show_plot : bool; whether to display plots (in addition to saving)

    phi : 2D numpy array; flux distribution
    """

    # build/solve system
    A = build_diffusion_mat(nx, ny, Dmat, SigA, dx, dy,
                            bc_left, bc_right, bc_bottom, bc_top)
    b = build_source_vector(Src, dx, dy)
    phi_flat = np.linalg.solve(A, b)
    phi = phi_flat.reshape((ny, nx))

    # export data
    if export_data:
        data_filename = f"{filename}_data.csv"
        export_flux_data(phi, dx, dy, data_filename)

    # plot
    if plot_type in ['2d', 'both']:
        plot_2d_filename = f"{filename}_2d" if plot_type == 'both' else filename
        plot_flux_2d(phi, dx, dy, plot_2d_filename, file_format, colormap)

    if plot_type in ['3d', 'both']:
        plot_3d_filename = f"{filename}_3d" if plot_type == 'both' else filename
        plot_flux_3d(phi, dx, dy, plot_3d_filename, file_format, colormap)

    return phi


def solve_diffusion_from_deck(
        filename,
        plot_type="2d",
        file_format="png",
        colormap="hot",
        export_data=True,
        show_plot=True
    ):
    """
    Load a .txt problem deck and call solve_diffusion()
    """

    # load input deck
    (materials, material_grid,
     sources, source_grid,
     grid_width, grid_height, microcells,
     bc_left_i, bc_right_i, bc_bottom_i, bc_top_i) = import_problem_txt(filename)

    # coarse grid dimensions (from the material/source grids)
    ny_coarse, nx_coarse = material_grid.shape

    # refined mesh dimensions
    nx = nx_coarse * microcells
    ny = ny_coarse * microcells

    # cell sizes to maintain physical dimensions
    dx = grid_width / nx
    dy = grid_height / ny

    # create material/source dictionaries
    mat_sigma_a = {m["index"]: m["sigma_a"] for m in materials}
    mat_sigma_s = {m["index"]: m["sigma_s"] for m in materials}
    src_strength = {s["index"]: s["strength"] for s in sources}

    # build refined meshes
    SigA = np.zeros((ny, nx))
    SigS = np.zeros((ny, nx))

    for j_coarse in range(ny_coarse):
        for i_coarse in range(nx_coarse):
            mat_idx = material_grid[j_coarse, i_coarse]
            sigma_a_val = mat_sigma_a.get(mat_idx, 0.0)
            sigma_s_val = mat_sigma_s.get(mat_idx, 0.0)

            for jj in range(microcells):
                for ii in range(microcells):
                    j_fine = j_coarse * microcells + jj
                    i_fine = i_coarse * microcells + ii
                    SigA[j_fine, i_fine] = sigma_a_val
                    SigS[j_fine, i_fine] = sigma_s_val

    D = 1.0 / (3.0 * (SigA + SigS))

    Src = np.zeros((ny, nx))
    for j_coarse in range(ny_coarse):
        for i_coarse in range(nx_coarse):
            sidx = source_grid[j_coarse, i_coarse]
            if sidx != 0:
                strength = src_strength.get(sidx, 0.0)

                for jj in range(microcells):
                    for ii in range(microcells):
                        j_fine = j_coarse * microcells + jj
                        i_fine = i_coarse * microcells + ii
                        Src[j_fine, i_fine] = strength

    # bcs
    bc_map = {1: "vacuum", 2: "reflective"}
    bc_left   = bc_map.get(bc_left_i, "vacuum")
    bc_right  = bc_map.get(bc_right_i, "vacuum")
    bc_bottom = bc_map.get(bc_bottom_i, "vacuum")
    bc_top    = bc_map.get(bc_top_i, "vacuum")

    # call solver
    phi = solve_diffusion(
        nx, ny, D, SigA, dx, dy, Src,
        bc_left=bc_left,
        bc_right=bc_right,
        bc_bottom=bc_bottom,
        bc_top=bc_top,
        plot_type=plot_type,
        filename=filename.replace(".txt", ""),
        file_format=file_format,
        export_data=export_data,
        colormap=colormap,
        show_plot=show_plot
    )

    return phi


def export_problem_txt(
        filename,
        materials,
        material_grid,
        sources,
        source_grid,
        grid_width,
        grid_height,
        microcells,
        bc_left,
        bc_right,
        bc_bottom,
        bc_top
    ):
    """
    Export a full input deck in the proper .txt format.
    """

    with open(filename, "w") as f:

        f.write("Materials\n")
        for m in materials:
            f.write(f"{m['name']}, {m['index']}, {m['sigma_a']}, {m['sigma_s']}, "
                    f"{m['color']}, {m['pattern']}\n")

        f.write("Material Grid\n")
        for row in material_grid:
            # CHANGED: Use space separator instead of no separator
            f.write(" ".join(str(int(x)) for x in row) + "\n")

        f.write("Sources\n")
        for s in sources:
            f.write(f"{s['name']}, {s['index']}, {s['strength']}, "
                    f"{s['color']}, {s['shape']}\n")

        f.write("Source Grid\n")
        for row in source_grid:
            # CHANGED: Use space separator instead of no separator
            f.write(" ".join(str(int(x)) for x in row) + "\n")

        f.write("Grid\n")
        f.write(f"{grid_width}, {grid_height}, {microcells}\n")
        f.write(f"{bc_left}, {bc_right}, {bc_bottom}, {bc_top}\n")

    print(f"Exported problem to {filename}")


def import_problem_txt(filename):
    """
    Import the .txt formatted problem file and return
    the appropriate variables for use in the code
    """

    section = None
    materials = []
    sources = []
    material_grid_lines = []
    source_grid_lines = []

    with open(filename, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # switch sections based on headers
            if line in ["Materials", "Material Grid", "Sources", "Source Grid", "Grid"]:
                section = line
                continue

            if section == "Materials":
                name, idx, sa, ss, color, pattern = [x.strip() for x in line.split(",")]
                materials.append({
                    "name": name,
                    "index": int(idx),
                    "sigma_a": float(sa),
                    "sigma_s": float(ss),
                    "color": int(color),
                    "pattern": int(pattern)
                })

            elif section == "Material Grid":
                material_grid_lines.append([int(x) for x in line.split()])

            elif section == "Sources":
                name, idx, strength, color, shape = [x.strip() for x in line.split(",")]
                sources.append({
                    "name": name,
                    "index": int(idx),
                    "strength": float(strength),
                    "color": int(color),
                    "shape": int(shape)
                })

            elif section == "Source Grid":
                source_grid_lines.append([int(x) for x in line.split()])

            elif section == "Grid":
                grid_width, grid_height, microcells = [float(x) if i < 2 else int(x)
                                                        for i, x in enumerate(line.split(","))]
                line2 = next(f).strip()
                bc_left, bc_right, bc_bottom, bc_top = [int(x) for x in line2.split(",")]
                break

    # convert grids to numpy
    material_grid = np.array(material_grid_lines, dtype=int)
    source_grid = np.array(source_grid_lines, dtype=int)

    return (materials, material_grid, sources, source_grid,
            grid_width, grid_height, microcells,
            bc_left, bc_right, bc_bottom, bc_top)


# example usage
if __name__ == "__main__":
    materials = [
        {"name": "fuel", "index": 1, "sigma_a": 0.1, "sigma_s": 0.9, "color": 1, "pattern": 1},
        {"name": "water", "index": 2, "sigma_a": 0.01, "sigma_s": 0.99, "color": 1, "pattern": 1},
    ]

    material_grid = np.array([
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1]
    ])

    sources = [
        {"name": "point", "index": 1, "strength": 1.0, "color": 1, "shape": 1},
    ]

    source_grid = np.array([
        [0, 1, 0],
        [0, 1, 0],
        [0, 1, 0],
    ])

    export_problem_txt(
        "problem1.txt",
        materials, material_grid,
        sources, source_grid,
        grid_width=3.0, grid_height=3.0, microcells=10,
        bc_left=1, bc_right=1, bc_bottom=1, bc_top=1
    )

    solve_diffusion_from_deck(
        "problem1.txt",
        plot_type="2d",
        file_format="png",
        colormap="hot",
        export_data=True,
        show_plot=True
    )
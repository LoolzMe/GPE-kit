import jax
import jax.numpy as jnp
import numpy as np


def export_state(filename: str, state: tuple):
    """Export a state tuple (psi, phi_dm) to a NumPy archive on the host."""
    psi_initial, auxiliary_field = state
    np.savez(
        filename,
        psi=np.asarray(jax.device_get(psi_initial)),
        aux=np.asarray(jax.device_get(auxiliary_field)),
    )
    saved_filename = filename if filename.endswith(".npz") else f"{filename}.npz"
    print(f"State successfully exported to {saved_filename}")


def import_state(filename: str) -> tuple:
    """Load a NumPy archive and transfer its arrays to the active JAX device."""
    if not filename.endswith(".npz"):
        filename += ".npz"

    with np.load(filename) as data:
        psi_loaded = jnp.asarray(data["psi"])
        aux_loaded = jnp.asarray(data["aux"])

    print(f"State successfully imported from {filename}")
    return (psi_loaded, aux_loaded)


def save_history(filename: str, history: dict):
    """Save the ITP convergence history dictionary to a compressed NumPy archive."""
    np.savez_compressed(filename, **{k: np.asarray(v) for k, v in history.items()})
    saved_filename = filename if filename.endswith(".npz") else f"{filename}.npz"
    print(f"Convergence history saved to {saved_filename}")


def load_history(filename: str) -> dict:
    """Load an ITP convergence history dictionary from disk."""
    if not filename.endswith(".npz"):
        filename += ".npz"

    with np.load(filename) as data:
        history = {k: data[k] for k in data.files}

    print(f"Convergence history loaded from {filename}")
    return history


def serialize_simulation_state(
    filename_prefix,
    state_macro,
    grid_macro,
    params,
    step_index,
    history=None,
):
    """Save the state, grid metadata, physical parameters, and optional history in one compressed archive."""
    filename = f"{filename_prefix}_step{step_index:05d}.npz"
    print(f"Initiating device-to-host transfer. Serializing to {filename}...")

    psi_macro, phi_macro = state_macro
    export_dict = {
        "psi": np.asarray(jax.device_get(psi_macro), dtype=np.complex128),
        "aux": np.asarray(jax.device_get(phi_macro), dtype=np.float64),
        "L_box": np.array(grid_macro.box_size, dtype=np.float64),
        "N_grid": np.array(grid_macro.N, dtype=np.int32),
        "RN": np.array(params.get("RN", 0.0), dtype=np.float64),
        "Omega": np.array(params.get("Omega", 0.0), dtype=np.float64),
        "G": np.array(params.get("G", 0.0), dtype=np.float64),
        "N_0": np.array(params.get("N_0", 100.0), dtype=np.float64),
        "step": np.array(step_index, dtype=np.int32),
    }
    if history is not None:
        for k, v in history.items():
            export_dict[f"hist_{k}"] = np.asarray(v)

    np.savez_compressed(filename, **export_dict)
    print("Serialization successful. Archive secured.")


def load_simulation_state(filename):
    """Load state arrays, metadata, and optional history from a single archive."""
    if not filename.endswith(".npz"):
        filename += ".npz"

    with np.load(filename) as data:
        psi_key = "psi" if "psi" in data else "psi_macro"
        phi_key = "aux" if "aux" in data else "phi_macro"
        state = (jnp.asarray(data[psi_key]), jnp.asarray(data[phi_key]))
        metadata = {
            "L_box": float(data["L_box"]) if "L_box" in data else float(data.get("L_macro", 3.5)),
            "N_grid": int(data["N_grid"]) if "N_grid" in data else int(data.get("N_macro", 129)),
            "RN": float(data.get("RN", 0.0)),
            "Omega": float(data.get("Omega", 0.0)),
            "G": float(data.get("G", 0.0)),
            "N_0": float(data.get("N_0", 100.0)),
            "step": int(data.get("step", 0)),
        }
        history = {
            k[5:]: data[k] for k in data.files if k.startswith("hist_")
        }

    return state, metadata, history
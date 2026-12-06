import jax
import jax.numpy as jnp
import numpy as np


def export_state(filename: str, state: tuple):
    """Export a state tuple to a NumPy archive on the host."""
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


def serialize_simulation_state(
    filename_prefix,
    state_macro,
    state_micro,
    grid_macro,
    grid_micro,
    params,
    step_index,
):
    """Save both grids' states and physical parameters in a compressed archive."""
    filename = f"{filename_prefix}_step{step_index:05d}.npz"
    print(f"Initiating device-to-host transfer. Serializing to {filename}...")

    psi_macro, phi_macro = state_macro
    psi_micro, phi_micro = state_micro
    export_dict = {
        "psi_macro": np.asarray(jax.device_get(psi_macro), dtype=np.complex128),
        "phi_macro": np.asarray(jax.device_get(phi_macro), dtype=np.float64),
        "L_macro": np.array(grid_macro.box_size, dtype=np.float64),
        "N_macro": np.array(grid_macro.N, dtype=np.int32),
        "psi_micro": np.asarray(jax.device_get(psi_micro), dtype=np.complex128),
        "phi_micro": np.asarray(jax.device_get(phi_micro), dtype=np.float64),
        "L_micro": np.array(grid_micro.box_size, dtype=np.float64),
        "N_micro": np.array(grid_micro.N, dtype=np.int32),
        "RN": np.array(params.get("RN", 0.0), dtype=np.float64),
        "Omega": np.array(params.get("Omega", 0.0), dtype=np.float64),
        "G": np.array(params.get("G", 0.0), dtype=np.float64),
        "step": np.array(step_index, dtype=np.int32),
    }

    np.savez_compressed(filename, **export_dict)
    print("Serialization successful. Archive secured.")


def load_simulation_state(filename):
    """Load macro and micro state arrays plus their structural metadata."""
    with np.load(filename) as data:
        state_macro = (data["psi_macro"], data["phi_macro"])
        state_micro = (data["psi_micro"], data["phi_micro"])
        metadata = {
            "L_macro": float(data["L_macro"]),
            "N_macro": int(data["N_macro"]),
            "L_micro": float(data["L_micro"]),
            "N_micro": int(data["N_micro"]),
            "RN": float(data["RN"]),
            "Omega": float(data["Omega"]),
            "G": float(data["G"]),
            "step": int(data["step"]),
        }

    return state_macro, state_micro, metadata

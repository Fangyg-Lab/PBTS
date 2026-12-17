# Population-balance tilt sampling

Use Python 3.12 with the packages in requirements.txt. From this directory run:

    python examples/estimate_from_segments.py examples/wq_window_prefix.npz root.json
    python examples/reconstruct_from_roots.py examples/wq_roots.npz fes.npz

The first example estimates a root using segment displacements and applied tilts. The second reconstructs a one-dimensional profile from window roots. The production_reference directory contains selected simulation and analysis source files. Site-specific paths in these sources require local configuration. The accompanying 01_inputs_outputs directory contains selected protocols, initial structures and input templates. These examples do not require a cluster or the production inputs.

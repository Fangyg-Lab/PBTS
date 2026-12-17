# Population-Balance Tilt Sampling for Gradient-Based Free-Energy Reconstruction

Source data for the manuscript figures and selected simulation inputs.
Figure numbering follows the 16 December 2026 manuscript and Supporting Information.

01_inputs_outputs/ contains selected simulation inputs and protocols.
02_figure_data/ contains the source material for Figures 1-7 and S1-S11. TOC/ contains the editable graphical abstract and its PNG preview. The curves and shaded regions in the PowerPoint file are separate editable objects.
03_code/ contains the numerical code, examples and selected production routines.

For Figures 2-7 and S1-S11, use Python 3.12 and the dependencies in 03_code/PBTS/requirements.txt. Figure 1 and the graphical abstract are supplied as artwork. From a figure directory under 02_figure_data run python scripts/plot.py. Output goes to figures/. In each of the 17 numerical figure folders, ARRAYS.json sits beside data/ and scripts/ and lists the retained keys, types and shapes. Load the data with numpy.load. WQ denotes Wolfe-Quapp and AD denotes alanine dipeptide. Free energies are in kBT. Model time uses the manuscript reporting convention.

The figure directories contain the arrays used by the plotting scripts, at their original precision. Figure 5a illustrates the AD backbone dihedrals. The schematic does not require numeric inputs. For the numerical examples and the scope of simulation inputs, see 03_code/PBTS/README.md. The paired AD data are described in 01_inputs_outputs/AD_vacuum/1D/Population_Mean_pairs/README.md.

This distribution supports reproduction of figures from processed data. It excludes raw trajectories, complete segment histories, exploratory runs, scheduler logs and intermediate analysis outputs. It does not support complete simulation restarts or independent reanalysis of every trajectory.

Run PLUMED examples from the directory containing plumed.dat so that relative PDB paths resolve. For production source files, export GMX_ENV with the local GROMACS environment script path. PBTS_AD_2D can override the AD_2D directory. Historical JSON protocols use <PROJECT_ROOT>, <GMX_ENV> and <LOCAL_QUEUE> for site-specific settings.

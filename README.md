# Supplementary Data S2
## Electric field screening for a 500 kV current transformer

S2 extends the reference results in Supplementary Data S1. Figures and tables can be read directly. The calculations use absolute pressure in MPa, length in mm, field in kV/mm and potential in kV. Composition columns are mole fractions unless labelled as percentages.

## Reading the results

* Section 4.3 and Table 9. front100.csv links row numbers on the complete reference front to the 67 reporting IDs. F27 denotes front row 27. P01 is the subset ID for row 75. The file lists both fixed-weight ranks and ranks after estimating the entropy weights from all 100 designs. subset_HV.csv gives the selection order from the initial pair onward. F27 enters at step 70.
* Section 6.1. interval30.csv pairs validation responses with 95% predictive limits computed from validation_predictions.csv. The two observations below the interval are cases 10 and 12.
* Sections 6.1 and 6.3. two/ holds direct rectangular medium-mesh results and two rounded-end resolutions per design. resolved_fields.csv contains the 300 numerical summaries. rounded_candidates.csv compares the same decision vectors after substituting the field at 0.05 mm end mesh size and 2 mm radius. A blank rounded rank denotes an infeasible design. These comparisons combine changes in shape and discretization.
* Section 6.1. three/ contains paired half-domain solutions for P01 and F27 at three resolutions, with and without an assumed grounded tube. three_summary.csv separates mesh-sensitive raw maxima from matched path maxima. Figure A in figures/ illustrates paths 0 and 4. The tube dimensions are assumptions for the sensitivity study.
* Section 6.3, Table 10 and Figure 6. scan/controlled_He_scan.csv gives the ten plotted compositions at the geometry, absolute pressure and N2:O2 ratio of P01. He_pct is the helium mole fraction in percent. The columns lam, Ebd0 and M_E give thermal conductivity in W/(m K), reference breakdown field in kV/mm and electric field screening margin. The five component scores and the composite score J follow. The 50% He point falls below the N2 lower bound and is shown only to illustrate the trend.
* scan/controlled_He_scan_dense.csv covers 0 to 50% He in steps of 0.01 percentage points. Among rows with within_composition_bounds set to True, J peaks at 0.54321 at 13.52% He. The vector artwork is in figures/fig6.svg.
* Section 6.4 and Table 12. margin67.csv uses S1 draws. extra33.csv.gz holds the 66,000 additional draws. margin100.csv summarizes 2,000 draws per candidate under the original surrogate. ge12 and ge15 are empirical fractions at or above the indicated threshold. lt15 is the count below 1.5. delta is the absolute difference between fifth percentiles at 1,000 and 2,000 draws. The full set has 199,296 of 200,000 draws at or above 1.5. Rounded-end calculations are nominal only.
* Section 6.4. oxygen.csv varies the penalty threshold, width and coefficient. mixture_forms.csv compares the linear, geometric and root mean square interpolations and the two oxygen input changes. search/benchmark.csv compares the terminal fronts of NSGA-II and NSGA-III at 20,000 evaluations per run. Files named III_ contain final populations in CSV and objective and constraint traces in NPZ.

## Reproduction

Use a working copy. Run the following commands in the extracted S2 directory with Python 3.12 and the packages in requirements.txt. Place the original S1 archive at S1.zip and extract it to S1/ so that S1/src and S1/data are present. S1 SHA-256 is 44c9a27f5cd93af2db4eafba12211b60a9cbf45276002157144b9a9c0466b0f1.

    python reproduce.py S1.zip --out review_tables
    python analysis.py S1
    python profiles.py
    python monte.py S1
    python benchmark.py S1
    python figs.py S1
    python tube_plot.py

The first command checks S1 hashes and writes five comparison tables to a new directory. The remaining scripts use the supplied tables and overwrite the corresponding outputs in the working copy. benchmark.py reuses saved NSGA-III runs. For fresh runs, start with an empty search/ in a separate copy. figs.py regenerates Figures 4a, 4b and 7. Figure 1 is an editable SVG schematic. The model in S1 is needed for monte.py and benchmark.py.

To reproduce the two helium scan tables, run the following command from the same working directory.

    python S1/main.py analyze --task scan --out scan_replay

Compare the two CSV files in scan_replay/scan/ with their counterparts in scan/. The command regenerates the data for Figure 6. The SVG is supplied separately.

## Optional field solves

The supplied text exports suffice for all comparisons. For new solves, use COMSOL Multiphysics 6.2 build 290 with the AC/DC Module. In a fresh working directory place the three Java files and extract S1 under S1/. Start with no two/ or three/ directory because existing completion records cause cases to be skipped. Compile each source with comsolcompile and run the class files with comsolbatch -inputfile in this order, keeping the working directory unchanged.

1. FrontChecks.class reads S1/models/comsol/reference_medium.mph and solves the three cases per design.
2. TubeChecks.class constructs and solves the twelve three-dimensional cases.
3. SampleTube.class samples the saved three-dimensional models.

Use the resulting two/ and three/ directories in a working copy of S2 for analysis.py and profiles.py. Solved MPH files are generated locally. CHECKSUMS.sha256 covers every distributed file except itself.

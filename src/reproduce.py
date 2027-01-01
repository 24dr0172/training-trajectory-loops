"""Recompute the measurements from local arrays and compare them to the reference rows."""
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def compare(reference, current):
    with reference.open(newline='') as a, current.open(newline='') as b:
        for line, (expected, actual) in enumerate(zip(csv.reader(a), csv.reader(b), strict=True), 1):
            for column, (left, right) in enumerate(zip(expected, actual, strict=True), 1):
                if left == right:
                    continue
                try:
                    if math.isclose(float(left), float(right), rel_tol=1e-7, abs_tol=1e-8):
                        continue
                except ValueError:
                    pass
                raise ValueError(f"{reference.name} row {line}, column {column}: {left} vs {right}")
    print("Verified", reference.name, flush=True)


def compare_games(out, games_only):
    import numpy as np
    ref = ROOT/'minmax'
    current = out/'minmax'
    names = ['results', 'projection', 'segments', 'gan_sampling', 'gan_matching','gan_horizons']
    if not games_only:
        names += ['thresholds','classifier_residuals']
    for name in names:
        compare(ref/(name+'.csv'), current/(name+'.csv'))
    with np.load(ref/'checkpoints.npz') as expected, np.load(current/'checkpoints.npz') as actual:
        assert set(expected.files)==set(actual.files)=={'bilinear',*(f'gan{i}' for i in range(5))}
        for name in expected.files:
            shape = (127,2) if name=='bilinear' else (401,26)
            assert actual[name].shape == expected[name].shape == shape
            assert np.isfinite(actual[name]).all()
            np.testing.assert_allclose(actual[name], expected[name], atol=1e-11, rtol=1e-10)
    print('Verified every joint parameter in five GAN runs and the bilinear check.', flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paper-only", action="store_true",
                      help="recompute the checkpoint, segment and cycle comparisons, then build and verify the paper figures and tables")
    mode.add_argument("--games-only", action="store_true", help="check five GAN runs and one bilinear example")
    mode.add_argument("--dense", action="store_true",
                        help="include full filtrations at each sampling rate for ResNet-20 and the nine densely sampled runs")
    mode.add_argument("--diagnostics-only",action="store_true",
                      help="recompute classifier metrics, endpoint ratios and five GAN fit checks")
    mode.add_argument("--windows-only", action="store_true",
                      help="recompute both planes of the 205 windows of the unmatched plain SGD runs, segment plots and endpoint checks")
    mode.add_argument("--followup-only",action="store_true",
                      help="verify the 28 runs and matched contrasts")
    mode.add_argument("--window-checks", action="store_true",
                      help="check training windows, predictions and saved runs, then compute the paper analyses")
    mode.add_argument("--verify-work", action="store_true",
                      help="check existing work/ outputs and regenerate LaTeX rows without refitting")
    parser.add_argument("--parallel",action="store_true",help="overlap independent studies on a multi-core workstation")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without Python optimization so all checks execute.")
    import hashlib
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ',1)
        with (ROOT/name).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest() == digest, name
    print("Verified archive inputs.",flush=True)
    if not args.games_only:
        cohort = ROOT / "data" / "cohort"
        with (cohort / "recipes.csv").open(newline="") as f:
            roster = {row["run"] for row in csv.DictReader(f)}
        assert len(roster) == 42
        assert {p.name for p in (ROOT/"data/learning").glob("*__metrics.npy")} == {
            name+"__metrics.npy" for name in roster
        }
        assert {p.name for p in cohort.glob("*.npy")} == {s+"__stepgram.npy" for s in roster}
        dense = ROOT / "data" / "resnet20"
        assert {p.parent.name for p in dense.glob("*/distances.npy")} == {"19001","19002","19003"}
    out = ROOT / "work"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as config:
        env = dict(os.environ, MPLCONFIGDIR=config, OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        def run(steps):
            for script in steps:
                print("Running", script, flush=True)
                cmd = [sys.executable,"-B",str(ROOT / "code" / (script+".py"))]
                if script=="sensitivity" and args.games_only:
                    cmd.append("--games-only")
                subprocess.run(cmd,env=env,check=True,cwd=ROOT)
        def paper():
            folder = out/'paper'
            for name in ('figures','tables'):
                (folder/name).mkdir(parents=True,exist_ok=True)
            def analysis(name,*args):
                subprocess.run([sys.executable,'-B',str(ROOT/'analysis'/(name+'.py')),*map(str,args)],
                               env=env,check=True,cwd=ROOT)
            data = folder/'residual_threshold.csv'
            reference = ROOT/'analysis/residual_threshold.csv'
            metrics = folder/'measurements'
            metrics.mkdir(exist_ok=True)
            for step in ('recalculate','summarize','validate_pairs','reference_counts',
                         'check_cycles','check_game','predictions'):
                print('Computing', step, flush=True)
                analysis(step,ROOT,metrics)
            analysis('export_tables',metrics)
            analysis('study',metrics)
            (metrics/'residual_threshold.csv').replace(data)
            compare(reference,data)
            analysis('checks',data)
            analysis('update_directions',metrics)
            analysis('time_scale',metrics)
            subprocess.run([sys.executable,'-B',str(ROOT/'step_size/verify.py')],env=env,check=True,cwd=ROOT)
            analysis('tables',ROOT,data,folder/'tables')
            analysis('figures',ROOT,data,folder/'figures')
            analysis('matched',folder,metrics)

            def comparison(name, *args):
                print('Computing', name, flush=True)
                script = ROOT / 'comparisons' / (name + '.py')
                subprocess.run([sys.executable, '-B', str(script), *map(str, args)],
                               env=env, check=True, cwd=ROOT)

            tables, figures = folder / 'tables', folder / 'figures'
            comparison('segment_checks', ROOT, '--tables', tables)
            comparison('cycle_checks', ROOT, '--tables', tables, '--csv', folder / 'plot_results.csv')
            compare(ROOT / 'comparisons/plot_results.csv', folder / 'plot_results.csv')
            for name, option, target in (('endpoint', '--csv', folder / 'observations.csv'),
                                         ('additional', '--output', folder)):
                print('Computing', name + '_checks', flush=True)
                script = ROOT / 'comparisons' / (name + '_checks.py')
                result = subprocess.run([sys.executable, '-B', str(script), str(ROOT), option, str(target)],
                                        env=env, check=True, cwd=ROOT, stdout=subprocess.PIPE)
                (folder / (name + '_summary.txt')).write_bytes(result.stdout)
            comparison('short_scans', ROOT, '--output', folder / 'short_checks')
            comparison('loop_selection', ROOT, '--csv', folder / 'loop_selection.csv')
            comparison('refit_pc23', ROOT, '--csv', folder / 'refit_pc23.csv')
            comparison('momentum_checks', ROOT, '--output', folder)
            compare(ROOT / 'comparisons/momentum_epochs.csv', folder / 'momentum_epochs.csv')
            comparison('paper_rows', folder)
            comparison('summaries', tables)
            comparison('plot_matched', ROOT, figures / 'matched.pdf', '--png', figures / 'matched.png')
            subprocess.run([sys.executable,'-B',str(ROOT/'window_checks/check_outputs.py')],env=env,check=True,cwd=ROOT)
        if args.paper_only:
            paper()
            return
        def followup():
            import shutil
            subprocess.run([sys.executable,"-B",str(ROOT/"followup/verify_study.py"),
                            "--output",str(out/"followup")],env=env,check=True,cwd=ROOT)
            (out/"tex").mkdir(exist_ok=True)
            shutil.copyfile(out/"followup/followup.tex",out/"tex/followup.tex")
            subprocess.run([sys.executable,"-B",str(ROOT/"validation/check.py")],
                           env=env,check=True,cwd=ROOT)
        def window_checks(render_reference=False):
            for name in (["run","render"] if render_reference else ["run"]):
                subprocess.run([sys.executable,"-B",str(ROOT/"window_checks"/(name+".py"))],
                               env=env,check=True,cwd=ROOT)
            refs = ROOT/"window_checks"/"expected"
            names = "boundary_audit boundary_summary direct_scans pair_audit panel_pairs seed_audit window_audit".split()
            assert {f.stem for f in refs.glob("*.csv")} == set(names)
            for name in names:
                compare(refs/(name+".csv"),out/"window_checks"/(name+".csv"))
            followup()
            subprocess.run([sys.executable,"-B",str(ROOT/"window_checks/transfer_checks.py"),"--check"],
                           env=env,check=True,cwd=ROOT)
            subprocess.run([sys.executable,"-B",str(ROOT/"momentum/verify.py")],
                           env=env,check=True,cwd=ROOT)
            if not render_reference:
                compare(ROOT/'momentum/expected/noise_screen.csv',out/'noise_screen.csv')
            subprocess.run([sys.executable,"-B",str(ROOT/"window_checks/check_outputs.py"),"--diagnostics"],
                           env=env,check=True,cwd=ROOT)
        if args.followup_only:
            followup()
            print("Follow-up verification passed.")
            return
        if args.window_checks:
            window_checks(True)
            paper()
            return
        games=["minmax","game_segments","minmax_projection","game_horizons"]
        window_steps = ["update_windows","check_windows","update_plot"]
        if args.diagnostics_only:
            run(["update_windows","check_windows","minmax","diagnostics"])
            for name in ("per_update","update_pairs","update_summary","endpoint_bounds",
                         "learning","gan_fit","window_ratios"):
                compare(ROOT/"tables"/(name+".csv"),out/(name+".csv"))
            compare(ROOT/"minmax/results.csv",out/"minmax/results.csv")
            print("Learning, residual and fit diagnostics passed.")
            return
        if args.windows_only:
            run(window_steps)
            for name in ("per_update","update_pairs","update_summary","endpoint_bounds"):
                compare(ROOT/"tables"/(name+".csv"),out/(name+".csv"))
            assert (out/"plots"/"updates.png").stat().st_size > 0
            assert (out/"plots"/"updates.pdf").stat().st_size > 0
            print("Window checks passed. Results are in",out)
            return
        if args.games_only:
            run(games+["sensitivity"])
        else:
            run(["provenance"])
            jobs=[["noise"],["resnet20","check_intervals","common","transfer",
                    "classifier_residuals","plots","check_examples","check_edge_cases",
                    "check_matching","check_epoch_geometry"],games,["supervised"],["cnn_checks"]]
            (out/"minmax").mkdir(exist_ok=True)
            if args.verify_work:
                print("Verifying previously computed work/ outputs.",flush=True)
            elif args.parallel:
                env.setdefault("NOISE_WORKERS","2")
                env.setdefault("PH_WORKERS","1")
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=3) as pool:
                    list(pool.map(run,jobs))
            else:
                for job in jobs: run(job)
            if not args.verify_work:
                run(["sensitivity","scheduled_checks","panel","qualifying","leading_cycles","dense_plots"])
                run(window_steps)
            run(["diagnostics","study_checks","check_controls"])
            subprocess.run([sys.executable,"-B",str(ROOT/"code/export_tables.py"),str(out),str(out/"tex")],
                            env=env,check=True,cwd=ROOT)
            window_checks()
            paper()
            if args.dense:
                run(["check_resnet20","check_supervised"])
    compare_games(out, args.games_only)
    if args.games_only:
        print("Game comparisons passed. Results are in", out/'minmax')
        return
    refs = sorted((ROOT/"tables").glob("*.csv"))
    expected = ['barcode_checks', 'cnn_grids', 'cnn_pairs', 'cnn_planes', 'cnn_scales', 'common', 'epoch_checks', 'intervals', 'matching_checks', 'noise', 'noise_summary', 'panel_intervals', 'panel_summary', 'pca_check', 'resnet20', 'resnet20_controls', 'resnet20_seeds', 'scale_curve', 'seed_outcomes', 'summary', 'supervised_grid', 'supervised_segments', 'transfer', 'weight_bars', 'weight_intervals']
    expected += ["control_checks","per_update","update_pairs","update_summary","endpoint_bounds",
                 "length_checks","matched_selection","matched_predictions","cycle_certificates",
                 "cycle_membership","learning","gan_fit","window_ratios"]
    assert {p.stem for p in refs} == set(expected)
    for ref in refs:
        compare(ref, out/ref.name)
    for plot in ("projections", "octagon", "intervals", "scale", "updates"):
        assert (out / "plots" / (plot + ".png")).stat().st_size > 0
    print("All comparisons passed. Results are in", out)


if __name__ == "__main__":
    main()

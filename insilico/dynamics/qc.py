#!/usr/bin/env python3
"""
Check Membrane Equilibration Quality

Analyzes energy, RMSD, and membrane properties to verify equilibration convergence.
"""

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def setup_logging(verbose: bool = False):
    """Configure logging"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )


def run_gmx_command(cmd: List[str], stdin_input: Optional[str] = None) -> Tuple[str, str]:
    """
    Run GROMACS command and capture output

    Args:
        cmd: Command list (e.g., ['gmx', 'energy', '-f', 'file.edr'])
        stdin_input: String to send to stdin (e.g., "10 0\n" for energy selection)

    Returns:
        (stdout, stderr) tuple
    """
    logging.debug("Running: %s", " ".join(str(c) for c in cmd))

    result = subprocess.run(
        cmd,
        input=stdin_input,
        capture_output=True,
        text=True,
        check=False
    )

    if result.returncode != 0:
        logging.warning("Command returned non-zero exit code: %d", result.returncode)

    return result.stdout, result.stderr


def parse_energy_output(stdout: str) -> Dict[str, List[float]]:
    """
    Parse gmx energy output to extract energy time series

    Returns:
        Dictionary mapping energy term names to lists of values
    """
    energies = {}
    current_term = None

    for line in stdout.split('\n'):
        line = line.strip()

        # Look for energy term statistics
        if line.startswith("Energy"):
            parts = line.split()
            if len(parts) >= 3:
                current_term = parts[1]

        # Parse average, error, RMSD, etc.
        if "Average" in line or "Err.Est" in line or "RMSD" in line:
            parts = line.split()
            for i, part in enumerate(parts):
                try:
                    value = float(part)
                    if current_term:
                        if current_term not in energies:
                            energies[current_term] = []
                        energies[current_term].append(value)
                except ValueError:
                    continue

    return energies


def check_energy_convergence(edr_file: Path, gmx_cmd: str = "gmx") -> Dict[str, any]:
    """
    Check energy convergence from EDR file

    Returns:
        Dictionary with convergence metrics
    """
    logging.info("Checking energy convergence: %s", edr_file.name)

    # Get potential energy
    cmd = [gmx_cmd, "energy", "-f", str(edr_file)]

    # Send "Potential\n" to select Potential energy
    stdout, stderr = run_gmx_command(cmd, stdin_input="Potential\n0\n")

    # Parse for statistics
    metrics = {
        "file": str(edr_file),
        "potential_avg": None,
        "potential_rmsd": None,
        "converged": False,
    }

    for line in stdout.split('\n'):
        if "Potential" in line and "Average" in line:
            parts = line.split()
            try:
                # Typical format: "Potential   Average    Err.Est   RMSD  ..."
                idx = parts.index("Potential") + 1
                if idx < len(parts):
                    metrics["potential_avg"] = float(parts[idx])
            except (ValueError, IndexError):
                pass

        if "Potential" in line and "RMSD" in line:
            parts = line.split()
            try:
                # Look for RMSD value
                for i, part in enumerate(parts):
                    if part == "RMSD" and i + 1 < len(parts):
                        metrics["potential_rmsd"] = float(parts[i + 1])
            except (ValueError, IndexError):
                pass

    # Simple convergence criterion: RMSD should be small relative to average
    if metrics["potential_avg"] and metrics["potential_rmsd"]:
        relative_fluctuation = abs(metrics["potential_rmsd"] / metrics["potential_avg"])
        metrics["relative_fluctuation"] = relative_fluctuation

        # Converged if fluctuations < 1% of average
        if relative_fluctuation < 0.01:
            metrics["converged"] = True
            logging.info("  ✓ Energy converged (fluctuation: %.2f%%)", relative_fluctuation * 100)
        else:
            logging.warning("  ✗ Energy not converged (fluctuation: %.2f%%)", relative_fluctuation * 100)
    else:
        logging.warning("  Could not determine convergence")

    return metrics


def check_structure_stability(gro_file: Path, trr_file: Path, gmx_cmd: str = "gmx") -> Dict[str, any]:
    """
    Check protein RMSD stability

    Returns:
        Dictionary with RMSD metrics
    """
    logging.info("Checking structure stability: %s", trr_file.name)

    metrics = {
        "file": str(trr_file),
        "rmsd_avg": None,
        "rmsd_max": None,
        "stable": False,
    }

    # Create temporary output for RMSD
    rmsd_xvg = trr_file.parent / "rmsd_temp.xvg"

    cmd = [
        gmx_cmd, "rms",
        "-s", str(gro_file),
        "-f", str(trr_file),
        "-o", str(rmsd_xvg),
    ]

    # Select "Backbone" group (usually option 4)
    stdout, stderr = run_gmx_command(cmd, stdin_input="Backbone\nBackbone\n")

    if not rmsd_xvg.exists():
        logging.warning("  Could not calculate RMSD")
        return metrics

    # Parse RMSD XVG file
    rmsd_values = []
    with open(rmsd_xvg) as f:
        for line in f:
            if line.startswith("#") or line.startswith("@"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    rmsd_values.append(float(parts[1]))  # RMSD in nm
                except ValueError:
                    continue

    # Clean up
    rmsd_xvg.unlink()

    if rmsd_values:
        rmsd_values = np.array(rmsd_values) * 10  # Convert nm to Å
        metrics["rmsd_avg"] = float(np.mean(rmsd_values))
        metrics["rmsd_max"] = float(np.max(rmsd_values))
        metrics["rmsd_std"] = float(np.std(rmsd_values))

        # Stable if max RMSD < 3 Å and std < 0.5 Å
        if metrics["rmsd_max"] < 3.0 and metrics["rmsd_std"] < 0.5:
            metrics["stable"] = True
            logging.info("  ✓ Structure stable (RMSD: %.2f ± %.2f Å)",
                        metrics["rmsd_avg"], metrics["rmsd_std"])
        else:
            logging.warning("  ✗ Structure drifting (RMSD: %.2f ± %.2f Å, max: %.2f Å)",
                          metrics["rmsd_avg"], metrics["rmsd_std"], metrics["rmsd_max"])
    else:
        logging.warning("  Could not parse RMSD values")

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Check membrane equilibration quality",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument("--equilibration_dir", type=Path, required=True,
                        help="Equilibration output directory (from phase3_5)")
    parser.add_argument("--gmx_cmd", type=str, default="gmx",
                        help="GROMACS command (default: gmx)")
    parser.add_argument("--verbose", action="store_true",
                        help="Verbose output")

    args = parser.parse_args()
    setup_logging(args.verbose)

    logging.info("=" * 70)
    logging.info("Membrane Equilibration Quality Check")
    logging.info("=" * 70)
    logging.info("Directory: %s", args.equilibration_dir)
    logging.info("")

    if not args.equilibration_dir.exists():
        logging.error("Equilibration directory not found: %s", args.equilibration_dir)
        return 1

    # Find all stage directories
    stage_dirs = sorted([d for d in args.equilibration_dir.iterdir()
                        if d.is_dir() and d.name.startswith("0")])

    if not stage_dirs:
        logging.error("No stage directories found")
        return 1

    logging.info("Found %d equilibration stages", len(stage_dirs))
    logging.info("")

    # Check each stage
    all_results = []

    for stage_dir in stage_dirs:
        logging.info("Analyzing stage: %s", stage_dir.name)
        logging.info("-" * 70)

        stage_results = {
            "stage": stage_dir.name,
            "directory": str(stage_dir),
        }

        # Find EDR file
        edr_files = list(stage_dir.glob("*.edr"))
        if edr_files:
            energy_metrics = check_energy_convergence(edr_files[0], args.gmx_cmd)
            stage_results["energy"] = energy_metrics
        else:
            logging.warning("  No EDR file found")

        # Find GRO and TRR files for RMSD check
        gro_files = list(stage_dir.glob("*.gro"))
        trr_files = list(stage_dir.glob("*.trr"))

        if gro_files and trr_files:
            rmsd_metrics = check_structure_stability(gro_files[0], trr_files[0], args.gmx_cmd)
            stage_results["structure"] = rmsd_metrics
        else:
            logging.warning("  No GRO/TRR files found for RMSD check")

        all_results.append(stage_results)
        logging.info("")

    # Final summary
    logging.info("=" * 70)
    logging.info("SUMMARY")
    logging.info("=" * 70)

    final_stage = all_results[-1] if all_results else None

    if final_stage:
        energy_converged = final_stage.get("energy", {}).get("converged", False)
        structure_stable = final_stage.get("structure", {}).get("stable", False)

        if energy_converged and structure_stable:
            logging.info("✓✓✓ Equilibration SUCCESSFUL")
            logging.info("  - Energy converged")
            logging.info("  - Structure stable")
            logging.info("")
            logging.info("Ready to proceed with refinement (Phase 5)")
            result = 0
        elif energy_converged:
            logging.warning("⚠ Equilibration PARTIAL")
            logging.warning("  - Energy converged")
            logging.warning("  - Structure may need more time")
            logging.info("")
            logging.info("Consider extending NPT equilibration time")
            result = 1
        else:
            logging.error("✗ Equilibration INCOMPLETE")
            logging.error("  - Energy not converged")
            logging.info("")
            logging.info("Recommendations:")
            logging.info("  1. Extend equilibration time (increase nsteps in MDP)")
            logging.info("  2. Check for clashes or unrealistic geometry")
            logging.info("  3. Consider using position restraints")
            result = 1
    else:
        logging.error("No stages analyzed")
        result = 1

    # Write summary JSON
    summary_path = args.equilibration_dir / "quality_check.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, fp=f, indent=2)

    logging.info("")
    logging.info("Quality check report: %s", summary_path)

    return result


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        logging.error("Quality check failed: %s", exc, exc_info=True)
        sys.exit(1)

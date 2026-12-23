"""Reproduce Chapter 23. The CSV goes to stdout. Run with PYTHONPATH=src."""
import csv
import sys
from insideopt.surrogates import fit_pes
from insideopt.water import training_set, benchmark, starts


def main():
    data = training_set()
    results = benchmark(fit_pes(data))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case","oh_start_angstrom","angle_start_deg","method","calls","rejected",
                     "final_gradient_norm","energy_Eh","oh_angstrom","angle_deg","success"])
    for rec in results:
        i = rec["case"]
        ok = (rec["gradient"] < 1e-5 and abs(rec["r"]-.94963) < .0005
              and abs(rec["angle"]-111.545) < .05)
        writer.writerow([i,*starts[i],rec["method"],rec["calls"],rec["rejected"],
                         f'{rec["gradient"]:.6g}', f'{rec["energy"]:.10f}',
                         f'{rec["r"]:.7f}', f'{rec["angle"]:.6f}',int(ok)])


if __name__ == "__main__":
    main()

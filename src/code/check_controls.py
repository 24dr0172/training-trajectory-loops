"""Cross-table checks for the exploratory comparisons. Percentages use unrounded inputs."""
from statistics import median
from metrics import OUT, rows


def read(name):
    return rows(OUT / (name+".csv"))


def med(records, column, places=2):
    return round(median(float(r[column]) for r in records), places)


def key(r):
    return r["seed"], r["process"], r["replicate"]


def main():
    pc = [r for r in read("per_update") if r["plane"]=="PC12" and int(r["eligible"])]
    falls = [r for r in pc if r["all_below"]=="1"]
    assert len(pc)==175 and len(falls)==14
    assert all(float(r["G_pp"])<0 for r in pc)
    assert sum(float(r["H_pp"])<=0 for r in pc)==8
    assert {r["seed"] for r in falls} == {str(s) for s in range(171301,171306)}
    gaps = [float(r["shortfall_pp"]) for r in falls]
    assert [round(f(gaps),2) for f in (min,max)] == [0.81,23.71]
    pc23 = [r for r in read("per_update") if r["plane"]=="PC23" and int(r["eligible"])]
    assert len(pc23)==205 and sum(float(r["G_pp"])>1e-4 for r in pc23)==132
    assert sum(int(r["all_below"]) for r in pc23)==137
    end = read("endpoint_bounds")
    assert len(end)==44 and all(float(r["prop6_best_pct"])==0 for r in pc+end)
    original = {(r["name"],r["method"]):r for r in read("intervals")}
    for r in end:
        a = original[r["run"],r["plane"]]
        assert int(a["eligible"])==int(r["eligible"])
        assert abs(100*float(a["full_best_eligible"])-float(r["full_best_pct"]))<1e-7
    case = [r for r in read("update_pairs") if
            (r["seed"],r["epoch"],r["plane"])==("171304","67","PC12")]
    assert [(int(r["start"]),int(r["end"]),round(float(r["projected_pct"]),2),
             round(float(r["full_pct"]),2)) for r in case] == [(9,11,17.43,0.),(9,12,20.39,1.75)]
    lead = [r for r in falls if r["seed"]=="171304" and r["epoch"]=="67"]
    assert [med(lead,k) for k in ("variance_pct","full_best_pct","projected_best_pct","B_pct")]==[
        60.68,62.75,44.79,10.21]
    scans = read("length_checks")
    assert sum(int(r["equal_length_intervals"]) for r in scans)==865
    assert all(r["positive_at_length"]=="0" for r in scans)
    assert max(int(r["longest_drop_gaps"]) for r in scans)==226
    assert [round(f(float(r["largest_peak_with_drop_pct"]) for r in scans),2)
            for f in (min,max)] == [2.02,2.54]
    certs = read("cycle_certificates")
    assert len(certs)==5 and sum(r["birth_component"]=="0" for r in read("cycle_membership"))==5
    assert med(certs,"prediction_pct")==57.71 and med(certs,"nearby_median_pct")==8.33
    assert med(read("panel_summary"),"triple")==66.82
    matched = read("matched_predictions")
    assert len(matched)==11 and sum(int(r["also_eligible"]) for r in matched)==6
    stats = [median(float(r["prediction_pct"]) for r in matched if r["seed"]==str(seed))
             for seed in range(171301,171306)]
    assert round(median(stats),2)==60.65
    noise = {key(r):r for r in read("noise")}
    extra = {key(r):r for r in read("control_checks")}
    assert set(extra)==set(noise) and len(noise)==95
    for idx, r in extra.items():
        assert float(r["short_max_pct"])<=float(noise[idx]["direct_pct"])+1e-7
    cnn, walk, quad, shuffle = [[r for r in extra.values() if r["process"]==name]
                                for name in ("cnn","walk","quadratic","shuffled")]
    assert all(float(r["pc23_G_pp"])>1e-4 for r in walk+quad)
    assert [med(x,"pc23_B_pct") for x in (walk,quad)]==[97.46,86.08]
    assert med([r for r in read("cnn_planes") if r["rate"]=="10" and r["plane"]=="PC23"],"B_pct")==73.40
    assert [med(x,"short_max_pct") for x in (cnn,walk,quad,shuffle)]==[25.14,0,0,23.27]
    assert round(max(float(r["short_max_pct"]) for r in quad),2)==1.35
    assert [f(int(r["first_gaps"]) for r in quad) for f in (min,max)]==[1534,1658]
    assert all(noise[key(r)]["start"]=="1" and int(r["short_pairs"])==0 for r in quad)
    assert all(r["qualifying"]==r["short_pairs"] for r in cnn)
    short = [r for r in shuffle if int(r["short_pairs"])>0]
    assert len(short)==27
    assert sum(float(noise[key(r)]["bound_pct"])+1e-8 >=
               float(noise[r["seed"],"cnn","0"]["bound_pct"]) for r in short)==8
    print("Verified paired comparisons, duration checks, representative edges and calibrated paths.")


if __name__ == "__main__":
    main()

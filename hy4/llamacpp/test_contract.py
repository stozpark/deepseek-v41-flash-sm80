import json
import unittest
from prepare import profile_groups
from bench import full_residency,rows_by_depth,summarize
from check_tests import check,check_coverage,expected_cases
from audit_log import audit


class Contracts(unittest.TestCase):
    def test_profiles(self):
        self.assertEqual(profile_groups("hc+w2+lid64"),["tests","hc","lid64","w2"])
        self.assertEqual(profile_groups("baseline"),["tests"])
        for bad in ("w2+w8","lid2+lid64","hc+hc","../../main",""):
            with self.assertRaises(ValueError): profile_groups(bad)

    def test_residency(self):
        full_residency("load: offloaded 79/79 layers to GPU")
        for bad in ("","offloaded 77/79 layers to GPU","offloaded 3/3 layers to GPU"):
            with self.assertRaises(RuntimeError): full_residency(bad)

    def test_bench(self):
        r={"n_prompt":0,"n_gen":128,"n_depth":4096,"avg_ts":10.}
        self.assertEqual(rows_by_depth([r],[4096])[4096],r)
        with self.assertRaises(RuntimeError): rows_by_depth([r],[32768])
        rec=[{"profile":p,"rows":{4096:dict(r,avg_ts=t)}} for p,t in
             [("a",10.),("b",15.),("b",14.),("a",10.)]]
        self.assertAlmostEqual(summarize(rec,[4096],"a","b")["4096"]["speedup"],1.45)
        with self.assertRaises(RuntimeError): summarize(rec[:-1],[4096],"a","b")

    def test_backend_summary(self):
        self.assertEqual(check("123/123 tests passed"),[("123","123")])
        for bad in ("0/0 tests passed","2/3 tests passed","unmatched","1/1 tests passed\nFAIL"):
            with self.assertRaises(RuntimeError): check(bad)

    def test_exact_case_coverage(self):
        for group,cases in expected_cases().items():
            lines=[f"{op}("+",".join(f"{k}={v}" for k,v in params.items())+"): OK"
                   for op,params in cases]
            self.assertEqual(check_coverage("\n".join(lines),group),len(cases))
            with self.assertRaises(RuntimeError):
                check_coverage("\n".join(lines[:-1]),group)
            with self.assertRaises(RuntimeError):
                check_coverage("\n".join(lines[:-1]+[lines[-1].replace("OK","not supported [CUDA0]")]),group)
            perf="\n".join(x.replace("OK","10 runs - 1.20 us/run - sample") for x in lines)
            self.assertEqual(check_coverage(perf,group,True),len(cases))

    def test_log_audit(self):
        self.assertEqual(audit("node # 10 (MUL_MAT_ID): ffn ( 1 MB) [CUDA0 x] use=1"),[])
        self.assertEqual(len(audit("node # 10 (MUL_MAT_ID): ffn ( 1 MB) [CPU x] use=1")),1)
        with self.assertRaises(RuntimeError): audit("no debug logs")

    def test_perf_selection(self):
        from autotune import perf_rows, score, eligible, full_score
        cases=expected_cases()["quant"]
        lines=[f"{op}("+",".join(f"{k}={v}" for k,v in params.items())+"): 10 runs - 2.00 us/run - sample"
               for op,params in cases]
        base=perf_rows("\n".join(lines),"quant")
        faster=perf_rows("\n".join(x.replace("2.00","1.50") for x in lines),"quant")
        metric=score(base,faster,"quant")
        self.assertAlmostEqual(metric["geomean_speedup"],4/3)
        self.assertTrue(eligible(metric))
        self.assertFalse(eligible(dict(metric,worst_case=.7)))
        self.assertAlmostEqual(full_score({"512":{"speedup":2},"4096":{"speedup":.5}})["geomean_speedup"],1.)

    def test_quality_gate(self):
        from quality import parse_quality, accepted, check_logits
        import tempfile
        import struct
        from pathlib import Path
        log="Mean KLD: 0.000123 +/- 0.000001\nMean ln(PPL(Q)/PPL(base)) : -0.00010\nSame top p: 99.5 +/- 0.1 %"
        self.assertTrue(accepted(parse_quality(log)))
        self.assertFalse(accepted(parse_quality(log.replace("99.5","90.0"))))
        with self.assertRaises(RuntimeError): parse_quality("no metrics")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"logits"
            c,v,n=256,1024,2
            nv=2*((v+1)//2)+4
            with path.open("wb") as f:
                f.write(b"_logits_"+struct.pack("<Iii",c,v,n))
                f.truncate(20+4*n*c+2*n*nv*(c-1-c//2))
            self.assertEqual(check_logits(path,c,n)["scored_tokens"],254)
            with self.assertRaises(RuntimeError):check_logits(path,c,1)

    def test_profile_report(self):
        from profile_report import parse
        csv="Time (%),Total Time (ns),Instances,Name\n70,700,10,mul_mat_vec_q\n30,300,5,flash_attn_ext_f16\n"
        rows=parse(csv)
        self.assertAlmostEqual(rows["quant_decode"]["fraction"],.7)
        self.assertEqual(rows["attention"]["launches"],5)
        with self.assertRaises(RuntimeError):parse("not a profile")


if __name__=="__main__":
    unittest.main()

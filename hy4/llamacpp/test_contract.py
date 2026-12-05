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


if __name__=="__main__":
    unittest.main()

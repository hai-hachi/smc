"""JSON save/load regression tests for the Streamlit study controls."""
import json
import unittest
from dataclasses import asdict
from smc_lab.study import StudyConfig
from smc_lab.config_io import encode_config,decode_config


class ConfigIOTests(unittest.TestCase):
    def test_roundtrip_all_parameters_and_selected_cases(self):
        cfg=StudyConfig(duration=45.,limit_physical=True,ignore_singularity=True,
                        reaching_saturation=True,eta1=.7,eta2=.4,phi1=.15,phi2=.3)
        raw=encode_config(cfg,[("rectilinear","a"),("circle","e")],["II.3","I.4"],
                          {"path":"rectilinear","start":"e","controller":"II.3"})
        restored=decode_config(raw)
        self.assertEqual(asdict(restored["study"]),asdict(cfg))
        self.assertEqual(restored["experiments"],[("rectilinear","a"),("circle","e")])
        self.assertEqual(restored["controllers"],["II.3","I.4"])
        self.assertEqual(restored["inspector"]["path"],"rectilinear")

    def test_initial_heading_config_roundtrip_and_old_defaults(self):
        cfg=StudyConfig(initial_heading=True,k_initial=4.5,initial_heading_tolerance_deg=3.)
        raw=encode_config(cfg,[],[])
        self.assertEqual(decode_config(raw)["study"],cfg)
        obj=json.loads(raw)
        for key in ("initial_heading","k_initial","initial_heading_tolerance_deg"):
            obj["study"].pop(key)
        restored=decode_config(json.dumps(obj))["study"]
        self.assertFalse(restored.initial_heading)
        self.assertEqual(restored.k_initial,3.)
        self.assertEqual(restored.initial_heading_tolerance_deg,5.)

    def test_terminal_heading_config_roundtrip_and_old_defaults(self):
        cfg=StudyConfig(terminal_heading=True,k_h=4.5)
        raw=encode_config(cfg,[],[])
        self.assertEqual(decode_config(raw)["study"],cfg)
        obj=json.loads(raw)
        obj["study"].pop("terminal_heading")
        obj["study"].pop("k_h")
        restored=decode_config(json.dumps(obj))["study"]
        self.assertFalse(restored.terminal_heading)
        self.assertEqual(restored.k_h,3.)

    def test_reject_incorrect_format_and_incompatible_flags(self):
        with self.assertRaisesRegex(ValueError,"Not an SMC"):
            decode_config("{}")
        cfg=StudyConfig()
        obj=json.loads(encode_config(cfg,[],[]))
        obj["study"]["ignore_singularity"]=True
        obj["study"]["limit_physical"]=False
        with self.assertRaisesRegex(ValueError,"requires physical"):
            decode_config(json.dumps(obj))
        obj["study"]["ignore_singularity"]=False
        obj["study"]["made_up_key"]=1
        with self.assertRaisesRegex(ValueError,"Unknown settings"):
            decode_config(json.dumps(obj))

    def test_old_square_selection_is_migrated_to_rectilinear(self):
        obj=json.loads(encode_config(StudyConfig(),[],["I.3"]))
        obj["experiments"]=[["square","a"]]
        obj["inspector"]["path"]="square"
        restored=decode_config(json.dumps(obj))
        self.assertEqual(restored["experiments"],[("rectilinear","a")])
        self.assertEqual(restored["inspector"]["path"],"rectilinear")


if __name__=="__main__":
    unittest.main()

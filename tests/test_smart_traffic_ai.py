"""Automated integration and unit tests for Smart-Traffic-AI."""

from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest

import cv2
from fastapi.testclient import TestClient
import numpy as np

from app import accidents, anpr, config, congestion, database, detector, emergency, main, reports, signals, violations, wrong_way


class SmartTrafficAITests(unittest.TestCase):
    """Non-destructive tests using isolated temporary SQLite databases."""

    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.test_db = Path(self._tmp_dir.name) / "test_traffic.db"
        database.init_db(self.test_db)

    def tearDown(self) -> None:
        self._tmp_dir.cleanup()

    def test_01_sqlite_persistence_and_analytics(self) -> None:
        """Verify unified 5-category snapshots persist and aggregate accurately."""
        database.record_snapshot(
            "clip_a.mp4",
            5,
            5,
            {
                "heavy_vehicle": 1,
                "normal_vehicle": 2,
                "bike": 1,
                "other": 1,
                "ambulance": 0,
            },
            "Low",
            db_path=self.test_db,
        )
        database.record_snapshot(
            "clip_a.mp4",
            9,
            10,
            {
                "heavy_vehicle": 2,
                "normal_vehicle": 4,
                "bike": 1,
                "other": 1,
                "ambulance": 1,
            },
            "Moderate",
            db_path=self.test_db,
        )
        analytics = database.get_analytics(limit=10, db_path=self.test_db)
        self.assertEqual(analytics["total_snapshots"], 2)
        self.assertEqual(
            analytics["category_breakdown"],
            {
                "heavy_vehicle": 2,
                "normal_vehicle": 4,
                "bike": 1,
                "other": 1,
                "ambulance": 1,
            },
        )
        self.assertEqual(analytics["congestion_summary"]["Low"], 1)
        self.assertEqual(analytics["congestion_summary"]["Moderate"], 1)

    def test_01b_non_destructive_schema_migration(self) -> None:
        """Verify legacy 4- and 5-column SQLite DBs migrate non-destructively into unified columns."""
        legacy_db = Path(self._tmp_dir.name) / "legacy.db"
        with closing(sqlite3.connect(str(legacy_db))) as conn, conn:
            conn.execute(
                """
                CREATE TABLE traffic_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    video_name TEXT NOT NULL,
                    total_vehicles INTEGER NOT NULL,
                    active_vehicles INTEGER NOT NULL,
                    car_count INTEGER NOT NULL,
                    motorcycle_count INTEGER NOT NULL,
                    bus_count INTEGER NOT NULL,
                    truck_count INTEGER NOT NULL,
                    congestion_level TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT INTO traffic_snapshots (
                    recorded_at, video_name, total_vehicles, active_vehicles,
                    car_count, motorcycle_count, bus_count, truck_count, congestion_level
                ) VALUES ('2026-12-08 00:08:34', 'legacy.mp4', 7, 0, 4, 1, 1, 1, 'Moderate')
                """
            )
        database.init_db(legacy_db)
        analytics = database.get_analytics(db_path=legacy_db)
        self.assertEqual(analytics["total_snapshots"], 1)
        self.assertEqual(
            analytics["category_breakdown"],
            {
                "heavy_vehicle": 2,
                "normal_vehicle": 4,
                "bike": 1,
                "other": 0,
                "ambulance": 0,
            },
        )

    def test_01c_unified_class_mapping(self) -> None:
        """Verify COCO and custom labels map cleanly into Heavy, Normal, Bike, Other, and Ambulance."""
        coco_mapped = detector.map_model_classes(
            {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 6: "train", 7: "truck"}
        )
        self.assertEqual(
            coco_mapped,
            {
                1: "other",
                2: "normal_vehicle",
                3: "bike",
                5: "heavy_vehicle",
                6: "other",
                7: "heavy_vehicle",
            },
        )
        self.assertNotIn(0, coco_mapped)

        custom_mapped = detector.map_model_classes(
            ["auto_rickshaw", "scooter", "suv", "lorry", "ambulance"]
        )
        self.assertEqual(
            custom_mapped,
            {
                0: "other",
                1: "bike",
                2: "normal_vehicle",
                3: "heavy_vehicle",
                4: "ambulance",
            },
        )

    def test_02_advanced_reports_and_csv(self) -> None:
        """Verify peak hour, daily/weekly reports, comparison, trend, date filter, and CSV."""
        with closing(sqlite3.connect(str(self.test_db))) as conn, conn:
            conn.executemany(
                """
                INSERT INTO traffic_snapshots (
                    recorded_at, video_name, total_vehicles, active_vehicles,
                    car_count, motorcycle_count, bus_count, truck_count, congestion_level
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    ("2026-12-01 09:10:00", "v1.mp4", 3, 4, 3, 0, 0, 0, "Low"),
                    ("2026-12-01 09:15:00", "v1.mp4", 6, 6, 5, 1, 0, 0, "Moderate"),
                    ("2026-12-08 18:05:00", "v2.mp4", 5, 12, 4, 0, 0, 1, "Moderate"),
                    ("2026-12-08 18:10:00", "v2.mp4", 10, 16, 7, 1, 1, 1, "Heavy"),
                ],
            )

        adv = database.get_advanced_analytics(db_path=self.test_db)
        self.assertEqual(adv["peak_hour"]["hour"], "18")
        self.assertEqual(len(adv["daily_report"]), 2)
        self.assertEqual(len(adv["weekly_report"]), 2)
        self.assertEqual(adv["comparison"]["latest_total"], 10)
        self.assertEqual(adv["trend"]["direction"], "Increasing")
        self.assertEqual(adv["available_dates"], ["2026-12-08", "2026-12-01"])

        day1 = database.get_advanced_analytics(date_filter="2026-12-01", db_path=self.test_db)
        self.assertEqual(len(day1["date_history"]), 2)
        self.assertEqual(day1["peak_hour"]["hour"], "09")

        for rtype in ("snapshots", "daily", "weekly"):
            fname, csv_text = database.export_csv(report_type=rtype, db_path=self.test_db)
            self.assertTrue(fname.endswith(".csv"))
            header = csv_text.splitlines()[0]
            self.assertIn("heavy_vehicle", header)
            self.assertIn("ambulance", header)
            self.assertGreaterEqual(len(csv_text.splitlines()), 2)

    def test_03_pdf_report_export(self) -> None:
        """Verify PDF report generates a valid %PDF binary document."""
        database.record_snapshot(
            "pdf_clip.mp4",
            5,
            11,
            {"heavy_vehicle": 1, "normal_vehicle": 4, "bike": 0, "other": 0, "ambulance": 0},
            "Moderate",
            db_path=self.test_db,
        )
        fname, pdf_bytes = reports.generate_pdf_report(db_path=self.test_db)
        self.assertTrue(fname.endswith(".pdf"))
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 1000)

    def test_04_congestion_intelligence_and_events(self) -> None:
        """Verify free-flow vs stationary jam scoring, zones, and SQLite congestion events."""
        analyzer = congestion.CongestionAnalyzer(
            on_event_start=lambda p: database.record_congestion_event(p, db_path=self.test_db),
            on_event_end=lambda eid, p: database.update_congestion_event_end(eid, p, db_path=self.test_db),
        )
        analyzer.update([(1, "normal_vehicle", (20, 40, 80, 100))], (360, 640, 3), "fast.mp4", now=1.0)
        fast = analyzer.update([(1, "normal_vehicle", (100, 120, 160, 180))], (360, 640, 3), "fast.mp4", now=2.0)
        self.assertEqual(fast["state"], "Free Flow")
        self.assertFalse(fast["alert_active"])

        analyzer.reset()
        jam_boxes = [
            (
                i,
                "heavy_vehicle" if i < 3 else "normal_vehicle",
                (20 + (i % 5) * 115, 30 + (i // 5) * 150, 125 + (i % 5) * 115, 160 + (i // 5) * 150),
            )
            for i in range(1, 11)
        ]
        for t in (0.0, 1.0, 2.0, 3.5, 4.5):
            jam = analyzer.update(jam_boxes, (360, 640, 3), "jam.mp4", now=t)
        self.assertGreaterEqual(jam["score"], 60)
        self.assertTrue(jam["alert_active"])
        self.assertEqual(jam["stopped_vehicles"], 10)

        analyzer.mark_finished()
        ev = database.get_congestion_events(db_path=self.test_db)
        self.assertEqual(ev["total_events"], 1)
        self.assertIsNotNone(ev["events"][0]["ended_at"])

    def _run_detector_on_clip(self, clip_path: Path, timeout_sec: float = 120.0) -> dict:
        det = detector.TrafficDetector(outputs_dir=Path(self._tmp_dir.name) / "clip_outputs")
        self.assertTrue(det.is_model_ready())
        det.load_video(clip_path)
        deadline = time.time() + timeout_sec
        max_active = 0
        max_score = 0
        finished = False
        try:
            while time.time() < deadline:
                st = det.get_stats()
                max_active = max(max_active, st["active_vehicles"])
                max_score = max(max_score, st["intelligence"]["score"])
                if st["video_finished"]:
                    finished = True
                    break
                time.sleep(0.25)
            final_stats = det.get_stats()
        finally:
            det.reset()
        self.assertTrue(finished, f"Expected clip {clip_path.name} to finish within {timeout_sec}s")
        final_stats["_max_active"] = max_active
        final_stats["_max_score"] = max_score
        return final_stats

    def test_05_real_videos_detection_tracking_and_reclassification(self) -> None:
        """Verify unified 5-category counting, track upgrade to ambulance, and real sample videos."""
        det = detector.TrafficDetector()
        det._update_metrics_after_frame(
            [
                (10, "heavy_vehicle", (10, 100, 70, 140)),
                (11, "normal_vehicle", (80, 100, 140, 140)),
                (12, "bike", (150, 100, 180, 140)),
                (13, "other", (190, 100, 225, 140)),
                (14, "normal_vehicle", (240, 100, 300, 140)),
            ],
            0,
            216,
        )
        det._update_metrics_after_frame(
            [
                (10, "heavy_vehicle", (10, 225, 70, 265)),
                (11, "normal_vehicle", (80, 225, 140, 265)),
                (12, "bike", (150, 225, 180, 265)),
                (13, "other", (190, 225, 225, 265)),
                (14, "normal_vehicle", (240, 225, 300, 265)),
            ],
            1,
            216,
        )
        # Simulate track #14 being upgraded to Ambulance on the next frame via OCR
        det._update_metrics_after_frame(
            [(14, "ambulance", (240, 250, 300, 290))],
            2,
            216,
        )
        stats_after = det.get_stats()
        det.reset()
        self.assertEqual(stats_after["total_vehicles"], 5)
        self.assertEqual(
            stats_after["counts"],
            {"heavy_vehicle": 1, "normal_vehicle": 1, "bike": 1, "other": 1, "ambulance": 1},
        )

        # Sample clip 1: regular multi-vehicle traffic
        sample_mp4 = config.UPLOADS_DIR / "traffics_mp4_afe9b737.mp4"
        self.assertTrue(sample_mp4.is_file(), f"Missing sample video: {sample_mp4}")
        res1 = self._run_detector_on_clip(sample_mp4, timeout_sec=120.0)
        self.assertGreater(res1["_max_active"], 0)
        self.assertGreater(res1["_max_score"], 0)
        self.assertGreater(res1["total_vehicles"], 0)
        self.assertEqual(res1["active_vehicles"], 0)
        self.assertEqual(res1["counts"]["ambulance"], 0)
        self.assertEqual(res1["emergency"]["emergency_count"], 0)
        self.assertEqual(res1["accidents"]["possible_accidents_count"], 0)
        self.assertEqual(res1["anpr"]["recognized_count"], 0)

        # Sample clip 2: Indian highway traffic with cars, buses/tempos, bikes, and auto-rickshaws
        indian_mp4 = config.UPLOADS_DIR / "WhatsApp_Video_2026-12-08_at_01_19_05_659bd593.mp4"
        if indian_mp4.is_file():
            res2 = self._run_detector_on_clip(indian_mp4, timeout_sec=140.0)
            self.assertGreater(res2["total_vehicles"], 10)
            self.assertGreater(res2["counts"]["normal_vehicle"], 0)
            self.assertGreater(res2["counts"]["heavy_vehicle"], 0)
            self.assertGreater(res2["counts"]["bike"], 0)
            # No false ambulance or false collision alerts on ordinary highway flow
            self.assertEqual(res2["emergency"]["emergency_count"], 0)
            self.assertEqual(res2["accidents"]["possible_accidents_count"], 0)
            self.assertEqual(res2["anpr"]["recognized_count"], 0)

    def test_06_fastapi_routes_and_error_handling(self) -> None:
        """Verify HTTP endpoints, clean non-phase dashboard labels, and friendly errors."""
        client = TestClient(main.app)

        dash = client.get("/")
        self.assertEqual(dash.status_code, 200)
        self.assertNotIn("Phase ", dash.text)
        for label in ("Heavy Vehicles", "Normal Vehicles", "Bikes", "Others", "Ambulances"):
            self.assertIn(label, dash.text)
        self.assertIn("Indian Number Plate Recognition (ANPR)", dash.text)
        self.assertIn("Traffic Violation Detection (Advisory Only)", dash.text)
        self.assertIn("Vehicle Tracking History (SQLite)", dash.text)
        self.assertIn("Download Processed MP4", dash.text)
        self.assertIn("anpr-status-filter", dash.text)
        self.assertIn("viol-plate-status-filter", dash.text)

        health = client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        h_json = health.json()
        self.assertNotIn("phase", h_json)
        self.assertIn("capabilities", h_json)
        self.assertTrue(h_json["supports_ambulance_ocr"])
        self.assertTrue(h_json["anpr_ocr_ready"])
        self.assertTrue(h_json["anpr_plate_model_ready"])
        self.assertEqual(h_json["anpr_plate_model_name"], "license_plate.pt")
        self.assertTrue(h_json["violations_helmet_model_ready"])
        self.assertTrue(h_json["violations_wrong_way_ready"])

        self.assertEqual(client.get("/api/stats").status_code, 200)
        self.assertEqual(client.get("/api/analytics").status_code, 200)
        self.assertEqual(client.get("/api/analytics/advanced").status_code, 200)
        self.assertEqual(client.get("/api/congestion").status_code, 200)
        self.assertEqual(client.get("/api/congestion/events").status_code, 200)
        self.assertEqual(client.get("/api/emergency").status_code, 200)
        self.assertEqual(client.get("/api/emergency/alerts").status_code, 200)
        self.assertEqual(client.get("/api/emergency/alerts?vehicle_type=invalid").status_code, 400)
        self.assertEqual(client.get("/api/signals").status_code, 200)
        self.assertEqual(client.get("/api/signals/history").status_code, 200)
        self.assertEqual(client.get("/api/signals/history?date=bad").status_code, 400)
        self.assertEqual(client.get("/api/accidents").status_code, 200)
        self.assertEqual(client.get("/api/accidents/events").status_code, 200)
        self.assertEqual(client.get("/api/accidents/events?date=bad").status_code, 400)
        self.assertEqual(client.get("/api/accidents/events?status=bad").status_code, 400)
        self.assertEqual(
            client.post("/api/accidents/999999/review", json={"status": "Reviewed"}).status_code,
            404,
        )
        self.assertEqual(client.get("/api/anpr").status_code, 200)
        self.assertEqual(client.get("/api/anpr/records").status_code, 200)
        self.assertEqual(client.get("/api/anpr/records?query=UP63").status_code, 200)
        self.assertEqual(client.get("/api/anpr/records?plate_status=Recognized").status_code, 200)
        self.assertEqual(client.get("/api/anpr/records?plate_status=Unreadable").status_code, 200)
        self.assertEqual(client.get("/api/anpr/records?plate_status=invalid").status_code, 400)
        self.assertEqual(client.get("/api/anpr/records?date=bad").status_code, 400)
        self.assertEqual(client.get("/api/anpr/snapshot/bad-name.png").status_code, 400)
        self.assertEqual(client.get("/api/anpr/snapshot/missing_123.jpg").status_code, 404)
        self.assertEqual(client.get("/api/violations").status_code, 200)
        self.assertEqual(client.get("/api/violations/history").status_code, 200)
        self.assertEqual(client.get("/api/violations/history?plate_status=Unreadable").status_code, 200)
        self.assertEqual(client.get("/api/violations/history?plate_status=bad").status_code, 400)
        self.assertEqual(client.get("/api/violations/stop-line").status_code, 200)
        self.assertEqual(client.get("/api/violations/wrong-way-config").status_code, 200)
        self.assertEqual(
            client.post(
                "/api/violations/wrong-way-config",
                json={"enabled": True, "layout_mode": "invalid_layout"},
            ).status_code,
            400,
        )
        self.assertEqual(
            client.post(
                "/api/violations/wrong-way",
                json={"vehicle_type": "spaceship", "confidence": 0.9},
            ).status_code,
            400,
        )
        self.assertEqual(
            client.post(
                "/api/violations/wrong-way",
                json={"vehicle_type": "normal_vehicle", "confidence": 1.5},
            ).status_code,
            400,
        )
        self.assertEqual(client.get("/api/violations/history?violation_type=invalid").status_code, 400)
        self.assertEqual(client.get("/api/violations/history?review_status=bad").status_code, 400)
        self.assertEqual(client.get("/api/violations/evidence/bad-name.png").status_code, 400)
        self.assertEqual(client.get("/api/violations/evidence/missing_123.jpg").status_code, 404)
        self.assertEqual(client.get("/api/violations/evidence/2026-12-09/wrong_way/missing_123.jpg").status_code, 404)
        self.assertEqual(client.get("/api/violations/evidence/2026-12-09/bad..folder/missing_123.jpg").status_code, 400)
        self.assertEqual(
            client.post("/api/violations/999999/review", json={"review_status": "Reviewed"}).status_code,
            404,
        )
        self.assertEqual(client.get("/api/tracks").status_code, 200)
        self.assertEqual(client.get("/api/tracks?vehicle_type=bad").status_code, 400)
        self.assertEqual(client.get("/api/video/output/bad..mp4").status_code, 400)
        self.assertEqual(client.get("/api/video/output/missing_output_123.mp4").status_code, 404)
        main.detector.reset()
        self.assertEqual(client.post("/api/video/start").status_code, 400)
        self.assertEqual(client.post("/api/video/pause").status_code, 200)
        self.assertEqual(client.post("/api/video/resume").status_code, 200)
        self.assertEqual(client.post("/api/video/stop").status_code, 200)

        for rtype in ("snapshots", "daily", "weekly"):
            res = client.get(f"/api/reports/csv?report_type={rtype}")
            self.assertEqual(res.status_code, 200)
            self.assertIn("text/csv", res.headers["content-type"])

        pdf_res = client.get("/api/reports/pdf")
        self.assertEqual(pdf_res.status_code, 200)
        self.assertIn("application/pdf", pdf_res.headers["content-type"])
        self.assertTrue(pdf_res.content.startswith(b"%PDF-"))

        bad_ext = client.post(
            "/api/upload",
            files={"file": ("not_a_video.txt", b"hello", "text/plain")},
        )
        self.assertEqual(bad_ext.status_code, 400)
        self.assertIn("Only .mp4", bad_ext.json()["detail"])

        empty_mp4 = client.post(
            "/api/upload",
            files={"file": ("empty.mp4", b"", "video/mp4")},
        )
        self.assertEqual(empty_mp4.status_code, 400)

        self.assertEqual(client.get("/api/analytics/advanced?date=invalid").status_code, 400)
        self.assertEqual(client.get("/api/reports/csv?report_type=bad").status_code, 400)
        self.assertEqual(client.get("/api/reports/pdf?date=invalid").status_code, 400)
        self.assertEqual(client.get("/api/congestion/events?severity=bad").status_code, 400)

    def test_07_emergency_ambulance_ocr_and_priority(self) -> None:
        """Verify AMBULANCE & mirrored text OCR recognition, non-ambulance rejection, and deduplication."""
        self.assertTrue(emergency.matches_ambulance_text("AMBULANCE")[0])
        self.assertTrue(emergency.matches_ambulance_text("ECNALUBMA")[0])
        self.assertFalse(emergency.matches_ambulance_text("GOODS CARRIER")[0])
        self.assertFalse(emergency.matches_ambulance_text("OKUL TASITI")[0])
        self.assertFalse(emergency.matches_ambulance_text("TAXI")[0])

        recognizer = emergency.AmbulanceTextRecognizer()
        self.assertTrue(recognizer.is_available())

        # Scene with mirrored AMBULANCE hood lettering and an ordinary GOODS CARRIER van
        scene = np.full((360, 640, 3), 210, dtype=np.uint8)
        hood_banner = np.full((38, 130, 3), 245, dtype=np.uint8)
        cv2.putText(hood_banner, "AMBULANCE", (4, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (15, 15, 210), 2)
        scene[120:158, 70:200] = cv2.flip(hood_banner, 1)

        van_banner = np.full((38, 160, 3), 245, dtype=np.uint8)
        cv2.putText(van_banner, "GOODS CARRIER", (4, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2)
        scene[120:158, 360:520] = van_banner

        is_amb, amb_conf, _ = recognizer.recognize_ambulance(scene, (50, 70, 220, 230))
        self.assertTrue(is_amb)
        self.assertGreaterEqual(amb_conf, config.EMERGENCY_CONFIDENCE_THRESHOLD)

        is_false, _, _ = recognizer.recognize_ambulance(scene, (340, 70, 540, 230))
        self.assertFalse(is_false)

        monitor = emergency.EmergencyMonitor(
            on_alert=lambda p: database.record_emergency_alert(p, db_path=self.test_db)
        )
        monitor.start_video(supports_emergency=False, supports_ambulance_ocr=True)
        snap1 = monitor.process_frame(
            [(101, "ambulance", amb_conf, (50, 70, 220, 230))],
            "amb_test.mp4",
            supports_emergency=False,
            supports_ambulance_ocr=True,
        )
        snap1_repeat = monitor.process_frame(
            [(101, "ambulance", amb_conf, (52, 72, 222, 232))],
            "amb_test.mp4",
            supports_emergency=False,
            supports_ambulance_ocr=True,
        )
        self.assertTrue(snap1["active_emergency"])
        self.assertEqual(snap1_repeat["emergency_count"], 1)

        stored = database.get_emergency_alerts(db_path=self.test_db)
        self.assertEqual(stored["total_alerts"], 1)
        self.assertEqual(stored["summary"]["ambulance"], 1)

        database.clear_emergency_alerts(db_path=self.test_db)
        self.assertEqual(database.get_emergency_alerts(db_path=self.test_db)["total_alerts"], 0)

    def test_08_signal_optimization_and_safety(self) -> None:
        """Verify low/medium/high green durations, conflict interlock, emergency preemption, and SQLite."""
        low_g = signals.calculate_green_duration(1.5)
        med_g = signals.calculate_green_duration(6.0)
        high_g = signals.calculate_green_duration(14.0)
        self.assertLess(low_g, med_g)
        self.assertLess(med_g, high_g)
        self.assertGreaterEqual(low_g, config.SIGNAL_MIN_GREEN_SEC)
        self.assertLessEqual(high_g, config.SIGNAL_MAX_GREEN_SEC)

        opt = signals.SignalOptimizer(
            on_signal_cycle=lambda p: database.record_signal_cycle(p, db_path=self.test_db)
        )
        opt.start_video("intersection.mp4", now=0.0)

        ew_heavy = [
            (1, "heavy_vehicle", (400, 20, 520, 140)),
            (2, "heavy_vehicle", (420, 40, 560, 160)),
            (3, "heavy_vehicle", (40, 240, 160, 340)),
            (4, "normal_vehicle", (80, 250, 160, 320)),
        ]
        s1 = opt.update(ew_heavy, [], (360, 640, 3), "intersection.mp4", now=2.0)
        self.assertTrue(s1["conflict_safe"])
        self.assertEqual(s1["corridors"]["NS"]["state"], "GREEN")
        self.assertEqual(s1["corridors"]["EW"]["state"], "RED")

        s2 = opt.update(ew_heavy, [], (360, 640, 3), "intersection.mp4", now=10.5)
        self.assertTrue(s2["conflict_safe"])
        self.assertEqual(s2["corridors"]["NS"]["state"], "YELLOW")
        self.assertEqual(s2["corridors"]["EW"]["state"], "RED")

        s3 = opt.update(ew_heavy, [], (360, 640, 3), "intersection.mp4", now=14.0)
        self.assertTrue(s3["conflict_safe"])
        self.assertEqual(s3["corridors"]["EW"]["state"], "GREEN")
        self.assertEqual(s3["corridors"]["NS"]["state"], "RED")
        self.assertGreater(s3["assigned_green_sec"], config.SIGNAL_MIN_GREEN_SEC)

        ns_ambulance = [(99, "ambulance", 0.90, (50, 30, 150, 130))]
        s4 = opt.update(ew_heavy, ns_ambulance, (360, 640, 3), "intersection.mp4", now=15.0)
        self.assertTrue(s4["conflict_safe"])
        self.assertEqual(s4["corridors"]["EW"]["state"], "YELLOW")
        self.assertEqual(s4["corridors"]["NS"]["state"], "RED")

        s5 = opt.update(ew_heavy, ns_ambulance, (360, 640, 3), "intersection.mp4", now=18.5)
        self.assertTrue(s5["conflict_safe"])
        self.assertTrue(s5["emergency_override"])
        self.assertEqual(s5["corridors"]["NS"]["state"], "GREEN")
        self.assertEqual(s5["corridors"]["EW"]["state"], "RED")

        hist = database.get_signal_history(db_path=self.test_db)
        self.assertGreaterEqual(hist["total_cycles"], 3)
        self.assertGreaterEqual(hist["emergency_overrides"], 1)

        database.clear_signal_history(db_path=self.test_db)
        self.assertEqual(database.get_signal_history(db_path=self.test_db)["total_cycles"], 0)

    def test_09_accident_detection_and_review(self) -> None:
        """Verify collision/sudden-stop detection, false-alarm suppression, deduplication, and SQLite review."""
        acc = accidents.AccidentDetector(
            on_accident_alert=lambda p: database.record_accident_event(p, db_path=self.test_db)
        )
        acc.start_video()

        for step, x in enumerate((40, 85, 130, 175)):
            normal = acc.update(
                [
                    (1, "normal_vehicle", (x, 120, x + 90, 200)),
                    (2, "normal_vehicle", (x + 25, 125, x + 115, 205)),
                ],
                (360, 640, 3),
                "normal_flow.mp4",
                now=float(step),
            )
            self.assertFalse(normal["active_alert"])
        self.assertEqual(normal["possible_accidents_count"], 0)

        acc.start_video()
        acc.update(
            [(10, "normal_vehicle", (100, 140, 190, 220)), (11, "heavy_vehicle", (360, 140, 470, 230))],
            (360, 640, 3),
            "collision.mp4",
            now=0.0,
        )
        acc.update(
            [(10, "normal_vehicle", (170, 140, 260, 220)), (11, "heavy_vehicle", (280, 140, 390, 230))],
            (360, 640, 3),
            "collision.mp4",
            now=1.0,
        )
        acc.update(
            [(10, "normal_vehicle", (220, 140, 310, 220)), (11, "heavy_vehicle", (235, 140, 345, 230))],
            (360, 640, 3),
            "collision.mp4",
            now=2.0,
        )
        snap = acc.update(
            [(10, "normal_vehicle", (221, 140, 311, 220)), (11, "heavy_vehicle", (235, 140, 345, 230))],
            (360, 640, 3),
            "collision.mp4",
            now=3.2,
        )
        self.assertTrue(snap["active_alert"])
        self.assertEqual(snap["possible_accidents_count"], 1)
        self.assertIsNotNone(snap["latest_alert"])
        self.assertEqual(snap["latest_alert"]["incident_type"], "Possible Collision")
        self.assertGreaterEqual(snap["latest_alert"]["confidence"], config.ACCIDENT_CONFIDENCE_THRESHOLD)

        snap_dup = acc.update(
            [(10, "normal_vehicle", (221, 140, 311, 220)), (11, "heavy_vehicle", (235, 140, 345, 230))],
            (360, 640, 3),
            "collision.mp4",
            now=4.2,
        )
        self.assertEqual(snap_dup["possible_accidents_count"], 1)

        stored = database.get_accident_events(db_path=self.test_db)
        self.assertEqual(stored["total_events"], 1)
        ev = stored["events"][0]
        self.assertEqual(ev["status"], "Pending Review")
        self.assertEqual(ev["camera_id"], config.CAMERA_ID)

        updated = database.review_accident_event(
            ev["id"], "Reviewed", "Verified simulated collision.", db_path=self.test_db
        )
        self.assertIsNotNone(updated)
        self.assertEqual(updated["status"], "Reviewed")
        self.assertEqual(updated["notes"], "Verified simulated collision.")

        after_rev = database.get_accident_events(db_path=self.test_db)
        self.assertEqual(after_rev["summary"]["Reviewed"], 1)
        self.assertEqual(after_rev["summary"]["Pending Review"], 0)

        database.clear_accident_events(db_path=self.test_db)
        self.assertEqual(database.get_accident_events(db_path=self.test_db)["total_events"], 0)

    def test_10_indian_anpr_detection_ocr_and_storage(self) -> None:
        """Verify Indian plate formats, OCR extraction, blur rejection, deduplication, and search."""
        # 1. Strict Indian plate format validation
        self.assertEqual(anpr.parse_indian_plate("UP63AB1234"), "UP63AB1234")
        self.assertEqual(anpr.parse_indian_plate("TG09AB1234"), "TG09AB1234")
        self.assertEqual(anpr.parse_indian_plate("IND MH 12 DE 1433"), "MH12DE1433")
        self.assertEqual(anpr.parse_indian_plate("DL-10-CA-9999"), "DL10CA9999")
        self.assertEqual(anpr.parse_indian_plate("22BH1234AB"), "22BH1234AB")
        self.assertIsNone(anpr.parse_indian_plate("34 LTJ 906"))  # foreign format
        self.assertIsNone(anpr.parse_indian_plate("XX99AB1234"))  # invalid state
        self.assertIsNone(anpr.parse_indian_plate("GOODS CARRIER"))
        self.assertIsNone(anpr.parse_indian_plate("AMBULANCE"))

        tmp_plates = Path(self._tmp_dir.name) / "plates"
        proc = anpr.ANPRProcessor(
            plates_dir=tmp_plates,
            on_plate_detected=lambda p: database.record_plate_detection(p, db_path=self.test_db),
        )
        proc.start_video()
        self.assertTrue(proc.is_ocr_ready())
        self.assertTrue(proc.is_plate_model_ready())

        # Also explicitly verify preserved contour fallback when plate model weights are missing
        fallback_proc = anpr.ANPRProcessor(
            plate_model_path=Path(self._tmp_dir.name) / "missing_plate.pt",
            plates_dir=tmp_plates,
        )
        self.assertFalse(fallback_proc.is_plate_model_ready())
        self.assertTrue(fallback_proc.is_ocr_ready())

        # Helper to synthesize clear 1-line and 2-line plates
        def make_vehicle_scene(lines: list[str], yellow: bool = False, blur: bool = False) -> np.ndarray:
            frame = np.full((360, 640, 3), 85, dtype=np.uint8)
            cv2.rectangle(frame, (180, 60), (460, 310), (195, 200, 210), -1)  # car body
            bg = (70, 215, 245) if yellow else (245, 248, 250)
            if len(lines) == 1:
                cv2.rectangle(frame, (240, 225), (400, 270), bg, -1)
                cv2.rectangle(frame, (240, 225), (400, 270), (20, 20, 20), 2)
                cv2.putText(frame, lines[0], (248, 256), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (15, 15, 20), 2)
            else:
                cv2.rectangle(frame, (255, 210), (385, 285), bg, -1)
                cv2.rectangle(frame, (255, 210), (385, 285), (20, 20, 20), 2)
                cv2.putText(frame, lines[0], (282, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (15, 15, 20), 2)
                cv2.putText(frame, lines[1], (265, 273), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (15, 15, 20), 2)
            if blur:
                frame[215:280, 235:405] = cv2.GaussianBlur(frame[215:280, 235:405], (21, 21), 8.0)
            return frame

        # 2. Single-line clear white HSRP plate UP63AB1234
        frame_up = make_vehicle_scene(["UP63AB1234"])
        snap1 = proc.process_frame(
            [(77, "normal_vehicle", (180, 60, 460, 310))],
            frame_up.shape,
            frame_up,
            "anpr_demo.mp4",
        )
        self.assertEqual(snap1["recognized_count"], 1)
        self.assertIsNotNone(snap1["latest_plate"])
        self.assertEqual(snap1["latest_plate"]["plate_number"], "UP63AB1234")
        self.assertEqual(snap1["latest_plate"]["track_id"], 77)
        self.assertTrue((tmp_plates / snap1["latest_plate"]["snapshot_filename"]).is_file())

        # Deduplication on repeated frame & duplicate plate on another track ID
        proc.process_frame([(77, "normal_vehicle", (182, 62, 462, 312))], frame_up.shape, frame_up, "anpr_demo.mp4")
        snap_dup = proc.process_frame([(88, "normal_vehicle", (180, 60, 460, 310))], frame_up.shape, frame_up, "anpr_demo.mp4")
        # Force past step interval to verify unique plate deduplication
        for _ in range(config.ANPR_STEP_INTERVAL):
            snap_dup = proc.process_frame([(88, "normal_vehicle", (180, 60, 460, 310))], frame_up.shape, frame_up, "anpr_demo.mp4")
        self.assertEqual(snap_dup["recognized_count"], 1)

        # 3. 2-line yellow commercial plate DL10 / CA9999 (tested on both YOLO + contour fallback)
        frame_2l = make_vehicle_scene(["DL10", "CA9999"], yellow=True)
        plate_2l, conf_2l, _, reason_2l = proc.recognize_plate_from_crop(frame_2l[170:310, 180:460])
        self.assertEqual(plate_2l, "DL10CA9999", f"Expected DL10CA9999 (reason={reason_2l})")
        self.assertGreaterEqual(conf_2l, config.ANPR_OCR_MIN_SCORE)

        fb_plate, fb_conf, _, fb_reason = fallback_proc.recognize_plate_from_crop(frame_2l[170:310, 180:460])
        self.assertEqual(fb_plate, "DL10CA9999", f"Expected fallback DL10CA9999 (reason={fb_reason})")
        self.assertGreaterEqual(fb_conf, config.ANPR_OCR_MIN_SCORE)

        # 4. Heavily blurred plate must NEVER produce a guessed registration number
        frame_blur = make_vehicle_scene(["KA01MJ2020"], blur=True)
        plate_blur, _, _, reason_blur = proc.recognize_plate_from_crop(frame_blur[215:280, 235:405])
        self.assertIsNone(plate_blur)
        self.assertEqual(reason_blur, "too_blurry")

        # 4b. Horizontally split OCR segments ('UP63' + 'AB1234') + perspective rectify + adaptive threshold
        merged_horiz = anpr._merge_multiline_ocr([
            ([[10, 20], [85, 20], [85, 50], [10, 50]], "UP63", 0.94),
            ([[98, 21], [210, 21], [210, 51], [98, 51]], "AB1234", 0.91),
        ])
        self.assertTrue(any(anpr.parse_indian_plate(txt) == "UP63AB1234" for txt, _, _ in merged_horiz))

        tilted = frame_up[215:280, 230:410].copy()
        rot_mat = cv2.getRotationMatrix2D((tilted.shape[1] / 2.0, tilted.shape[0] / 2.0), -8.0, 1.0)
        tilted = cv2.warpAffine(tilted, rot_mat, (tilted.shape[1], tilted.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        rectified = anpr.rectify_plate_perspective(tilted)
        self.assertEqual(rectified.shape[0] > 0 and rectified.shape[1] > 0, True)
        adapt_img = anpr.preprocess_plate_crop(rectified, high_contrast=True, adaptive_thresh=True)
        self.assertEqual(adapt_img.ndim, 3)
        rect_plate, _, _, _ = fallback_proc.recognize_plate_from_crop(rectified)
        self.assertEqual(rect_plate, "UP63AB1234")

        # 4c. Blurry inspected track marks explicitly as Unreadable + late upgrade when plate clears
        res_unread = proc.inspect_track_now(
            track_id=95,
            vehicle_type="normal_vehicle",
            box=(180, 60, 460, 310),
            frame_shape=frame_blur.shape,
            source_frame=frame_blur,
            video_name="anpr_demo.mp4",
        )
        self.assertEqual(res_unread, "")
        unread_rows = database.get_plate_detections(plate_status="Unreadable", db_path=self.test_db)
        self.assertEqual(unread_rows["filtered_count"], 1)
        self.assertEqual(unread_rows["plates"][0]["plate_number"], "Unreadable")
        self.assertEqual(unread_rows["plates"][0]["track_id"], 95)
        self.assertTrue((tmp_plates / unread_rows["plates"][0]["snapshot_filename"]).is_file())

        # Late clear read for the exact same track_id upgrades Unreadable -> KA01MJ2020 cleanly
        frame_ka = make_vehicle_scene(["KA01MJ2020"])
        proc.inspect_track_now(
            track_id=95,
            vehicle_type="normal_vehicle",
            box=(180, 60, 460, 310),
            frame_shape=frame_ka.shape,
            source_frame=frame_ka,
            video_name="anpr_demo.mp4",
        )
        upgraded_rows = database.get_plate_detections(db_path=self.test_db)
        self.assertEqual(upgraded_rows["recognized_total"], 2)
        self.assertEqual(upgraded_rows["unreadable_total"], 0)

        # 5. SQLite storage + search API behavior
        all_rows = database.get_plate_detections(db_path=self.test_db)
        self.assertEqual(all_rows["total_plates"], 2)
        matched = database.get_plate_detections(query="UP63", db_path=self.test_db)
        self.assertEqual(matched["filtered_count"], 1)
        empty = database.get_plate_detections(query="ZZZZ99", db_path=self.test_db)
        self.assertEqual(empty["filtered_count"], 0)

        database.clear_plate_detections(db_path=self.test_db, plates_dir=tmp_plates)
        self.assertEqual(database.get_plate_detections(db_path=self.test_db)["total_plates"], 0)
        self.assertEqual(list(tmp_plates.glob("*.jpg")), [])

    def test_11_traffic_violations_and_evidence(self) -> None:
        """Verify Triple Riding, Red Light/Stop Line, Helmet model gating, Wrong-Way hook, ANPR linking & SQLite review."""
        # 1. Helmet label mapping
        self.assertEqual(
            violations.map_helmet_classes({0: "With Helmet", 1: "no_helmet", 2: "motorcycle"}),
            {0: "with_helmet", 1: "without_helmet"},
        )

        tmp_evidence = Path(self._tmp_dir.name) / "evidence"
        confirmed_plates: dict[int, str] = {}
        det = violations.ViolationDetector(
            helmet_model_path=Path(self._tmp_dir.name) / "nonexistent_helmet.pt",
            evidence_dir=tmp_evidence,
            on_violation=lambda p: database.record_violation(p, db_path=self.test_db),
            anpr_plate_lookup=lambda tid: confirmed_plates.get(tid, ""),
        )
        det.start_video()
        self.assertFalse(det.is_helmet_model_ready())

        frame = np.full((360, 640, 3), 90, dtype=np.uint8)
        bike_box = (120, 140, 220, 260)
        two_riders = [
            (201, 0.85, (125, 110, 165, 220)),
            (202, 0.82, (168, 112, 208, 222)),
        ]
        three_riders = two_riders + [(203, 0.80, (145, 114, 185, 224))]

        signal_snap_ew_red = {
            "running": True,
            "lanes": {
                "north": {"lane_id": "north", "label": "Northbound", "signal_state": "GREEN"},
                "south": {"lane_id": "south", "label": "Southbound", "signal_state": "GREEN"},
                "east": {"lane_id": "east", "label": "Eastbound", "signal_state": "RED"},
                "west": {"lane_id": "west", "label": "Westbound", "signal_state": "RED"},
            },
        }

        # 2. Without models/helmet.pt, 2 riders + duplicate overlapping box + nearby standing pedestrian -> 0 violations
        dup_and_ped = two_riders + [
            (299, 0.42, (126, 111, 164, 219)),  # near-identical duplicate box on rider #201
            (300, 0.88, (226, 70, 275, 290)),   # tall adjacent bystander pedestrian outside bike body
        ]
        for _ in range(4):
            snap_ok = det.update(
                [(12, "bike", bike_box)],
                dup_and_ped,
                signal_snap_ew_red,
                frame.shape,
                frame,
                "viol_demo.mp4",
            )
        self.assertEqual(snap_ok["total_violations"], 0)

        # 3. Triple Riding (>= 3 riders sustained across TRIPLE_RIDING_PERSIST_FRAMES) + later ANPR backfill
        for _ in range(config.TRIPLE_RIDING_PERSIST_FRAMES + 1):
            snap_tr = det.update(
                [(12, "bike", bike_box)],
                three_riders,
                signal_snap_ew_red,
                frame.shape,
                frame,
                "viol_demo.mp4",
            )
        self.assertEqual(snap_tr["counts"]["triple_riding"], 1)
        self.assertEqual(snap_tr["total_violations"], 1)
        self.assertEqual(snap_tr["latest_violation"]["plate_number"], "Unreadable")
        self.assertEqual(snap_tr["latest_violation"]["plate_status"], "Unreadable")
        ev_file = snap_tr["latest_violation"]["evidence_filename"]
        self.assertTrue(ev_file and (tmp_evidence / ev_file).is_file())

        # Deduplicate repeated triple-riding detections & backfill plate when ANPR confirms later
        det.notify_plate_confirmed(12, "KA01MJ2020")
        database.update_violation_plate("viol_demo.mp4", 12, "KA01MJ2020", db_path=self.test_db)
        rows_tr = database.get_violations(violation_type="triple_riding", db_path=self.test_db)
        self.assertEqual(rows_tr["filtered_count"], 1)
        self.assertEqual(rows_tr["violations"][0]["plate_number"], "KA01MJ2020")

        # 4. Red Light & Configurable Stop Line checks
        # 4a. Disabled stop line must NEVER trigger red-light alerts even if vehicle crosses during RED
        det.set_stop_line(False, 0.65)
        car_west_pre = (100, 170, 210, 225)   # west quadrant (y=197 < stop_y=234)
        car_west_post = (100, 215, 210, 285)  # crossed stop_y=250 in RED west lane
        det.update([(31, "normal_vehicle", car_west_pre)], [], signal_snap_ew_red, frame.shape, frame, "viol_demo.mp4")
        snap_disabled = det.update(
            [(31, "normal_vehicle", car_west_post)], [], signal_snap_ew_red, frame.shape, frame, "viol_demo.mp4"
        )
        self.assertEqual(snap_disabled["counts"]["red_light"], 0)

        # 4b. Enabled stop line at 65% (y=234): GREEN Northbound crossing -> 0; Ambulance RED crossing -> 0; Car RED crossing -> 1 + linked ANPR
        det.set_stop_line(True, 0.65)
        confirmed_plates[33] = "UP63AB1234"
        north_pre = (100, 170, 200, 215)
        north_post = (100, 220, 200, 275)  # wait: bottom-left is west; top-left split_y=180 is north -> test east (top-right RED) or west (bottom-left RED)
        # Verify NS GREEN Northbound crossing stays above split_y or GREEN lane causes 0 alerts
        det.update(
            [
                (40, "ambulance", (80, 185, 190, 235)),
                (33, "normal_vehicle", (80, 185, 190, 235)),
                (41, "normal_vehicle", (100, 120, 180, 165)),
            ],
            [],
            signal_snap_ew_red,
            frame.shape,
            frame,
            "viol_demo.mp4",
        )
        snap_rl = det.update(
            [
                (40, "ambulance", (80, 225, 190, 285)),      # ambulance exempt on RED
                (33, "normal_vehicle", (80, 225, 190, 285)), # west RED crossed stop_y=234 -> 1 alert!
                (41, "normal_vehicle", (100, 130, 180, 175)),# north above line -> 0
            ],
            [],
            signal_snap_ew_red,
            frame.shape,
            frame,
            "viol_demo.mp4",
        )
        self.assertEqual(snap_rl["counts"]["red_light"], 1)
        rl_row = database.get_violations(violation_type="red_light", db_path=self.test_db)["violations"][0]
        self.assertEqual(rl_row["track_id"], 33)
        self.assertEqual(rl_row["plate_number"], "UP63AB1234")

        # 5. Helmet Detection gated on model presence + head size clarity
        class _FakeBoxes:
            def __init__(self, cls_id: int, conf_val: float) -> None:
                self._cls = [cls_id]
                self._conf = [conf_val]

            @property
            def cls(self):
                class _T:
                    def __init__(self, v): self._v = v
                    def int(self): return self
                    def cpu(self): return self
                    def tolist(self): return self._v
                return _T(self._cls)

            @property
            def conf(self):
                class _T:
                    def __init__(self, v): self._v = v
                    def cpu(self): return self
                    def tolist(self): return self._v
                return _T(self._conf)

            def __len__(self) -> int:
                return len(self._cls)

        class _FakeHelmetModel:
            def __init__(self, cls_id: int) -> None:
                self.cls_id = cls_id
                self.names = {0: "with_helmet", 1: "without_helmet"}

            def predict(self, crop, **kwargs):
                class _R:
                    def __init__(self, boxes): self.boxes = boxes
                return [_R(_FakeBoxes(self.cls_id, 0.88))]

        fake_helmet_path = Path(self._tmp_dir.name) / "helmet.pt"
        fake_helmet_path.write_bytes(b"mock")
        det_h = violations.ViolationDetector(
            helmet_model_path=fake_helmet_path,
            evidence_dir=tmp_evidence,
            on_violation=lambda p: database.record_violation(p, db_path=self.test_db),
        )
        det_h._helmet_model = _FakeHelmetModel(cls_id=1)  # without_helmet
        det_h._helmet_classes = {0: "with_helmet", 1: "without_helmet"}
        det_h._helmet_model_attempted = True
        det_h.start_video()

        # 5a. Tiny unclear head crop (< 24px) must NOT generate helmet violation
        tiny_bike = [(55, "bike", (300, 200, 340, 250))]
        tiny_rider = [(501, 0.85, (305, 195, 322, 235))]  # 17px wide, head height ~16px
        for _ in range(config.HELMET_PERSIST_FRAMES + 1):
            snap_tiny = det_h.update(tiny_bike, tiny_rider, {}, frame.shape, frame, "helmet_clip.mp4")
        self.assertEqual(snap_tiny["counts"]["helmet"], 0)

        # 5b. Clear head crop with without_helmet sustained triggers deduplicated helmet violation
        clear_bike = [(56, "bike", (360, 130, 470, 280))]
        clear_rider = [(502, 0.88, (380, 90, 445, 240))]  # head ROI ~65x63px
        for _ in range(config.HELMET_PERSIST_FRAMES + 1):
            snap_no_h = det_h.update(clear_bike, clear_rider, {}, frame.shape, frame, "helmet_clip.mp4")
        self.assertEqual(snap_no_h["counts"]["helmet"], 1)

        # 6. Wrong-Way hook, SQLite filtering, review status updates, and clean clear
        self.assertTrue(
            det.ingest_wrong_way_violation(
                "viol_demo.mp4",
                "other",
                99,
                0.86,
                details="Auto-rickshaw entered opposite lane.",
                frame_shape=frame.shape,
                source_frame=frame,
                box=(420, 150, 520, 240),
            )
            if hasattr(det, "ingest_wrong_way_violation")
            else det.ingest_wrong_way_event(
                video_name="viol_demo.mp4",
                vehicle_type="other",
                track_id=99,
                confidence=0.86,
                details="Auto-rickshaw entered opposite lane.",
                frame_shape=frame.shape,
                source_frame=frame,
                box=(420, 150, 520, 240),
            )
        )
        all_viols = database.get_violations(db_path=self.test_db)
        self.assertEqual(all_viols["total_violations"], 4)  # triple_riding + red_light + helmet + wrong_way
        self.assertEqual(all_viols["type_counts"]["wrong_way"], 1)

        reviewed = database.review_violation(all_viols["violations"][0]["id"], "Reviewed", db_path=self.test_db)
        self.assertEqual(reviewed["review_status"], "Reviewed")
        filtered_rev = database.get_violations(review_status="Reviewed", db_path=self.test_db)
        self.assertEqual(filtered_rev["filtered_count"], 1)

        # Stop-line SQLite persistence check
        saved_sl = database.set_stop_line_config(False, 0.72, db_path=self.test_db)
        self.assertFalse(saved_sl["enabled"])
        self.assertAlmostEqual(saved_sl["line_ratio"], 0.72, places=2)

        database.clear_violations(db_path=self.test_db, evidence_dir=tmp_evidence)
        self.assertEqual(database.get_violations(db_path=self.test_db)["total_violations"], 0)
        self.assertEqual(list(tmp_evidence.rglob("*.jpg")), [])

    def test_12_real_helmet_model_and_wrong_way_tracking(self) -> None:
        """Verify downloaded helmet.pt weights + WrongWayDetector layouts, jitter filter, ambulance exemption & DB config."""
        # 1. Real models/helmet.pt presence, class mapping, and CPU clarity-gated predict
        self.assertTrue(config.HELMET_MODEL_PATH.is_file())
        self.assertGreater(config.HELMET_MODEL_PATH.stat().st_size, 5_000_000)

        tmp_evidence = Path(self._tmp_dir.name) / "ww_evidence"
        confirmed_plates = {14: "MH12DE1433"}
        det = violations.ViolationDetector(
            helmet_model_path=config.HELMET_MODEL_PATH,
            evidence_dir=tmp_evidence,
            on_violation=lambda p: database.record_violation(p, db_path=self.test_db),
            anpr_plate_lookup=lambda tid: confirmed_plates.get(tid, ""),
        )
        det.start_video()
        self.assertTrue(det.is_helmet_model_ready())
        self.assertTrue(det._ensure_helmet_model_loaded())
        self.assertEqual(set(det._helmet_classes.values()), {"with_helmet", "without_helmet"})

        frame = np.full((360, 640, 3), 95, dtype=np.uint8)
        # Tiny unclear rider (< 24px head ROI) must be skipped safely without crashing or emitting
        tiny_label, tiny_conf = det._inspect_helmet_for_rider(
            (901, 0.85, (200, 200, 218, 240)), frame.shape, frame
        )
        self.assertIsNone(tiny_label)
        self.assertEqual(tiny_conf, 0.0)
        # Normal size ROI runs CPU predict without exception
        det._inspect_helmet_for_rider((902, 0.88, (220, 80, 310, 250)), frame.shape, frame)

        # 2. Wrong-Way Detector: disabled by default -> 0 alerts even for moving traffic
        snap0 = det.get_snapshot()
        self.assertTrue(snap0["wrong_way_module_present"])
        self.assertFalse(snap0["wrong_way"]["enabled"])
        for step in range(8):
            y = 280 - step * 25
            s_dis = det.update([(10, "normal_vehicle", (280, y, 360, y + 60))], [], {}, frame.shape, frame, "ww.mp4")
        self.assertEqual(s_dis["counts"]["wrong_way"], 0)

        # 3. Single One-Way Mode (permitted flow: "down")
        det.start_video()
        det.set_wrong_way_config(True, layout_mode="single_one_way", primary_direction="down")
        for step in range(8):
            dy_down = 40 + step * 24
            dy_up = 270 - step * 24
            jx = 420 + (2 if step % 2 == 0 else -2)
            det_list = [
                (11, "normal_vehicle", (80, dy_down, 150, dy_down + 55)),      # valid downward flow
                (12, "normal_vehicle", (jx, 170, jx + 60, 225)),             # parked vehicle with +-2px jitter
                (13, "ambulance", (200, dy_up, 275, dy_up + 60)),            # exempt ambulance going opposite
                (14, "normal_vehicle", (300, dy_up, 375, dy_up + 60)),       # TRUE WRONG-WAY moving UP + linked ANPR!
            ]
            s_one = det.update(det_list, [], {}, frame.shape, frame, "ww_oneway.mp4")

        self.assertEqual(s_one["counts"]["wrong_way"], 1)
        ww_rows = database.get_violations(violation_type="wrong_way", db_path=self.test_db)["violations"]
        self.assertEqual(len(ww_rows), 1)
        self.assertEqual(ww_rows[0]["track_id"], 14)
        self.assertEqual(ww_rows[0]["plate_number"], "MH12DE1433")
        self.assertTrue(ww_rows[0]["evidence_filename"] and (tmp_evidence / ww_rows[0]["evidence_filename"]).is_file())

        # Verify parked jitter, downward flow, and ambulance produced zero alerts
        flagged_tids = {r["track_id"] for r in ww_rows}
        self.assertNotIn(11, flagged_tids)
        self.assertNotIn(12, flagged_tids)
        self.assertNotIn(13, flagged_tids)

        # 4. Split Vertical Divided Carriageway Mode (Left -> down, Right -> up)
        det.start_video()
        det.set_wrong_way_config(
            True,
            layout_mode="split_vertical",
            primary_direction="down",
            secondary_direction="up",
            split_ratio=0.50,
        )
        for step in range(8):
            y_down = 45 + step * 24
            y_up = 275 - step * 24
            det_split = [
                (21, "normal_vehicle", (90, y_down, 160, y_down + 55)),      # Left moving down -> OK
                (22, "normal_vehicle", (450, y_up, 520, y_up + 55)),         # Right moving up -> OK
                (23, "bike", (170, y_up, 230, y_up + 55)),                   # Left bike moving up -> WRONG-WAY
            ]
            s_split = det.update(det_split, [], {}, frame.shape, frame, "ww_split.mp4")
        # Duplicate persistence check: running 4 more steps must NOT add duplicate row for #23
        for step in range(8, 12):
            y_up = max(20, 275 - step * 24)
            s_split = det.update([(23, "bike", (170, y_up, 230, y_up + 55))], [], {}, frame.shape, frame, "ww_split.mp4")

        self.assertEqual(s_split["counts"]["wrong_way"], 1)

        # 5. SQLite wrong-way config persistence & clean cleanup
        saved_ww = database.set_wrong_way_config(
            True,
            layout_mode="split_vertical",
            primary_direction="down",
            secondary_direction="up",
            split_ratio=0.55,
            db_path=self.test_db,
        )
        self.assertTrue(saved_ww["enabled"])
        self.assertAlmostEqual(saved_ww["split_ratio"], 0.55, places=2)
        self.assertEqual(database.get_wrong_way_config(db_path=self.test_db)["primary_direction"], "down")

        database.clear_violations(db_path=self.test_db, evidence_dir=tmp_evidence)
        self.assertEqual(database.get_violations(db_path=self.test_db)["total_violations"], 0)
        self.assertEqual(list(tmp_evidence.rglob("*.jpg")), [])

    def test_13_phase15_playback_outputs_tracking_and_dedup(self) -> None:
        """Verify Start/Pause/Resume/Stop, processed MP4 output, organized evidence, vehicle_tracks & DB dedup."""
        tmp_outputs = Path(self._tmp_dir.name) / "outputs"
        tmp_evidence = Path(self._tmp_dir.name) / "evidence"
        src_real = Path("uploads/traffics_mp4_afe9b737.mp4")
        sample_clip = Path(self._tmp_dir.name) / "clip_short.mp4"
        has_real_vehicles = False
        if src_real.is_file():
            # Trim first 60 real frames (~10s CPU runtime) while keeping real tracked vehicles intact
            in_cap = cv2.VideoCapture(str(src_real))
            fps_val = in_cap.get(cv2.CAP_PROP_FPS) or 25.0
            rw = int(in_cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            rh = int(in_cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
            vw = cv2.VideoWriter(str(sample_clip), cv2.VideoWriter_fourcc(*"mp4v"), fps_val, (rw, rh))
            written = 0
            while written < 60:
                ok_r, r_frm = in_cap.read()
                if not ok_r:
                    break
                vw.write(r_frm)
                written += 1
            vw.release()
            in_cap.release()
            has_real_vehicles = written >= 30
        if not has_real_vehicles:
            vw = cv2.VideoWriter(str(sample_clip), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 360))
            for _ in range(30):
                vw.write(np.full((360, 640, 3), 80, dtype=np.uint8))
            vw.release()
        orig_size = sample_clip.stat().st_size

        det = detector.TrafficDetector(
            on_snapshot=lambda *a: None,
            on_tracks_flush=lambda sk, recs: database.upsert_vehicle_tracks(sk, recs, db_path=self.test_db),
            outputs_dir=tmp_outputs,
            stop_line_enabled=False,
            wrong_way_config={"enabled": False},
        )
        det._violation_detector._evidence_dir = tmp_evidence

        try:
            det.load_video(sample_clip)
            for _ in range(120):
                s = det.get_stats()
                if s["playback"]["frames_processed"] >= 3:
                    break
                time.sleep(0.1)
            s_play = det.get_stats()
            self.assertEqual(s_play["playback"]["state"], "playing")
            self.assertGreaterEqual(s_play["playback"]["frames_processed"], 1)

            # Pause & confirm frame processing holds steady
            s_pause = det.pause()
            self.assertEqual(s_pause["playback"]["state"], "paused")
            self.assertTrue(s_pause["playback"]["can_resume"])
            paused_frames = s_pause["playback"]["frames_processed"]
            time.sleep(0.35)
            self.assertLessEqual(det.get_stats()["playback"]["frames_processed"] - paused_frames, 1)

            # Resume & then Stop
            s_res = det.resume()
            self.assertEqual(s_res["playback"]["state"], "playing")
            time.sleep(0.25)
            s_stop = det.stop()
            self.assertEqual(s_stop["playback"]["state"], "stopped")
            self.assertTrue(s_stop["playback"]["can_start"])
            self.assertTrue(s_stop["video_finished"])

            # Start / Replay to full completion and verify playable processed MP4 output
            first_session = s_stop["playback"]["session_key"]
            s_restart = det.start()
            self.assertNotEqual(s_restart["playback"]["session_key"], first_session)
            for _ in range(600):
                st = det.get_stats()
                if st["video_finished"]:
                    break
                time.sleep(0.2)
            s_done = det.get_stats()
            self.assertEqual(s_done["playback"]["state"], "completed")
            self.assertEqual(s_done["playback"]["progress_pct"], 100.0)
            out_name = s_done["playback"]["output_filename"]
            self.assertTrue(out_name.endswith(".mp4"))
            out_path = tmp_outputs / out_name
            self.assertTrue(out_path.is_file())
            out_cap = cv2.VideoCapture(str(out_path))
            self.assertTrue(out_cap.isOpened())
            self.assertGreater(int(out_cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0)
            out_cap.release()
            self.assertEqual(sample_clip.stat().st_size, orig_size)  # Original input untouched

            # Verify SQLite vehicle_tracks table populated and searchable (when real vehicles detected)
            tracks_res = database.get_vehicle_tracks(db_path=self.test_db)
            if has_real_vehicles:
                self.assertGreater(tracks_res["total_tracks"], 0)
                self.assertEqual(s_done["tracking"]["unique_tracks"], len(det._track_history))
        finally:
            det.reset()

        # Verify Organized Evidence path (YYYY-MM-DD/type/viol_*.jpg) + SQLite session dedup
        v_det = violations.ViolationDetector(
            evidence_dir=tmp_evidence,
            on_violation=lambda p: database.record_violation(p, db_path=self.test_db),
        )
        v_det.start_video(session_key="sess_dedup_1")
        frame = np.full((360, 640, 3), 90, dtype=np.uint8)
        self.assertTrue(
            v_det.ingest_wrong_way_event(
                video_name="dedup_clip.mp4",
                vehicle_type="normal_vehicle",
                track_id=88,
                confidence=0.87,
                frame_shape=frame.shape,
                source_frame=frame,
                box=(100, 100, 220, 220),
            )
        )
        ev_file = v_det.get_snapshot()["latest_violation"]["evidence_filename"]
        self.assertIn("/wrong_way/", ev_file)
        self.assertTrue((tmp_evidence / ev_file).is_file())

        # Direct DB duplicate call with same session_key + violation_type + track_id must NOT duplicate row
        dup_id1 = database.record_violation(v_det.get_snapshot()["latest_violation"], db_path=self.test_db)
        dup_id2 = database.record_violation(v_det.get_snapshot()["latest_violation"], db_path=self.test_db)
        self.assertEqual(dup_id1, dup_id2)
        self.assertEqual(database.get_violations(db_path=self.test_db)["total_violations"], 1)

        database.clear_violations(db_path=self.test_db, evidence_dir=tmp_evidence)
        database.clear_vehicle_tracks(db_path=self.test_db)
        self.assertEqual(database.get_vehicle_tracks(db_path=self.test_db)["total_tracks"], 0)
        self.assertEqual(list(tmp_evidence.rglob("*.jpg")), [])

    def test_14_coupled_anpr_and_all_violations(self) -> None:
        """Verify coupled Violation + ANPR linkage, on-demand OCR & Unreadable across all 5 violation types."""
        tmp_plates = Path(self._tmp_dir.name) / "coupled_plates"
        tmp_evidence = Path(self._tmp_dir.name) / "coupled_evidence"

        def make_plate_frame(plate_lines: list[str], car_box: tuple[int, int, int, int], blur: bool = False) -> np.ndarray:
            frame = np.full((360, 640, 3), 85, dtype=np.uint8)
            x1, y1, x2, y2 = car_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (195, 200, 210), -1)
            cx = (x1 + x2) // 2
            py = y1 + int((y2 - y1) * 0.65)
            if len(plate_lines) == 1:
                px1, py1, px2, py2 = cx - 78, py - 22, cx + 78, py + 22
                cv2.rectangle(frame, (px1, py1), (px2, py2), (245, 248, 250), -1)
                cv2.rectangle(frame, (px1, py1), (px2, py2), (20, 20, 20), 2)
                cv2.putText(frame, plate_lines[0], (px1 + 8, py2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (15, 15, 20), 2)
            else:
                px1, py1, px2, py2 = cx - 64, py - 34, cx + 64, py + 34
                cv2.rectangle(frame, (px1, py1), (px2, py2), (70, 215, 245), -1)
                cv2.rectangle(frame, (px1, py1), (px2, py2), (20, 20, 20), 2)
                cv2.putText(frame, plate_lines[0], (px1 + 22, py1 + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (15, 15, 20), 2)
                cv2.putText(frame, plate_lines[1], (px1 + 10, py2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (15, 15, 20), 2)
            if blur:
                frame[max(0, y1):min(360, y2), max(0, x1):min(640, x2)] = cv2.GaussianBlur(
                    frame[max(0, y1):min(360, y2), max(0, x1):min(640, x2)], (21, 21), 8.0
                )
            return frame

        class _FakeHelmetModel:
            names = {0: "with_helmet", 1: "without_helmet"}
            cls_to_emit = 1

            def predict(self, crop, **kwargs):
                class _DynamicBoxes:
                    def __init__(self, cid):
                        self._c = [cid]
                    @property
                    def cls(self):
                        c = self._c
                        class _T:
                            def int(self): return self
                            def cpu(self): return self
                            def tolist(self): return c
                        return _T()
                    @property
                    def conf(self):
                        class _T:
                            def cpu(self): return self
                            def tolist(self): return [0.90]
                        return _T()
                    def __len__(self): return 1

                class _R:
                    def __init__(self, cid):
                        self.boxes = _DynamicBoxes(cid)
                return [_R(self.cls_to_emit)]

        fake_helmet_path = Path(self._tmp_dir.name) / "coupled_helmet.pt"
        fake_helmet_path.write_bytes(b"mock")

        anpr_proc = anpr.ANPRProcessor(
            plates_dir=tmp_plates,
            on_plate_detected=lambda p: database.record_plate_detection(p, db_path=self.test_db),
        )
        v_det = violations.ViolationDetector(
            helmet_model_path=fake_helmet_path,
            evidence_dir=tmp_evidence,
            on_violation=lambda p: database.record_violation(p, db_path=self.test_db),
            anpr_plate_lookup=anpr_proc.get_plate_for_track,
            anpr_inspect_fn=lambda tid, vt, bx, fs, sf, vn: anpr_proc.inspect_track_now(tid, vt, bx, fs, sf, vn),
        )
        fake_hm = _FakeHelmetModel()
        v_det._helmet_model = fake_hm
        v_det._helmet_classes = {0: "with_helmet", 1: "without_helmet"}
        v_det._helmet_model_attempted = True

        anpr_proc.start_video()
        v_det.start_video(session_key="coupled_sess")

        # 1. Helmet violation on bike #101 -> triggers on-demand ANPR & couples MH12DE1433 directly
        bike_box = (180, 90, 440, 320)
        bike_frame = make_plate_frame(["MH12DE1433"], bike_box)
        rider_101 = [(801, 0.90, (250, 70, 340, 220))]
        fake_hm.cls_to_emit = 1  # without_helmet
        for _ in range(config.HELMET_PERSIST_FRAMES):
            v_det.update([(101, "bike", bike_box)], rider_101, {}, bike_frame.shape, bike_frame, "coupled.mp4")

        # 2. Triple Riding on blurry bike #102 (riders with helmets) -> records Unreadable, zero dup
        fake_hm.cls_to_emit = 0  # with_helmet
        tr_box = (180, 90, 440, 320)
        blur_bike_frame = make_plate_frame(["DL10", "CA9999"], tr_box, blur=True)
        three_riders = [
            (811, 0.85, (210, 70, 260, 210)),
            (812, 0.85, (265, 70, 315, 210)),
            (813, 0.85, (320, 70, 370, 210)),
        ]
        for _ in range(config.TRIPLE_RIDING_PERSIST_FRAMES + 1):
            v_det.update([(102, "bike", tr_box)], three_riders, {}, blur_bike_frame.shape, blur_bike_frame, "coupled.mp4")

        # 3. Red Light / Stop Line violation on car #103 -> coupled with UP63AB1234
        v_det.set_stop_line(True, 0.65)
        sig_red = {
            "running": True,
            "lanes": {
                "west": {"lane_id": "west", "label": "Westbound", "signal_state": "RED"},
                "north": {"lane_id": "north", "label": "Northbound", "signal_state": "GREEN"},
                "south": {"lane_id": "south", "label": "Southbound", "signal_state": "GREEN"},
                "east": {"lane_id": "east", "label": "Eastbound", "signal_state": "RED"},
            },
        }
        car103_pre = (40, 120, 290, 280)
        car103_post = (40, 195, 290, 345)
        rl_frame = make_plate_frame(["UP63AB1234"], car103_post)
        v_det.update([(103, "normal_vehicle", car103_pre)], [], sig_red, rl_frame.shape, rl_frame, "coupled.mp4")
        v_det.update([(103, "normal_vehicle", car103_post)], [], sig_red, rl_frame.shape, rl_frame, "coupled.mp4")

        # 4. Wrong-Way driving on blurry car #104 moving UP in single_one_way(down) -> Unreadable + zero dup
        v_det.set_stop_line(False, 0.65)
        v_det.set_wrong_way_config(True, layout_mode="single_one_way", primary_direction="down")
        for step in range(8):
            cy = 275 - step * 24
            ww_box = (180, cy - 110, 440, min(355, cy + 40))
            ww_frame = make_plate_frame(["22BH1234AB"], ww_box, blur=True)
            v_det.update([(104, "normal_vehicle", ww_box)], [], sig_red, ww_frame.shape, ww_frame, "coupled.mp4")

        all_v = database.get_violations(db_path=self.test_db)
        self.assertEqual(all_v["total_violations"], 4)
        self.assertEqual(all_v["summary"], {"helmet": 1, "triple_riding": 1, "red_light": 1, "wrong_way": 1})

        by_type = {row["violation_type"]: row for row in all_v["violations"]}
        self.assertEqual(by_type["helmet"]["track_id"], 101)
        self.assertEqual(by_type["helmet"]["plate_number"], "MH12DE1433")
        self.assertEqual(by_type["helmet"]["plate_status"], "Recognized")
        self.assertTrue((tmp_evidence / by_type["helmet"]["evidence_filename"]).is_file())

        self.assertEqual(by_type["triple_riding"]["track_id"], 102)
        self.assertEqual(by_type["triple_riding"]["plate_number"], "Unreadable")
        self.assertEqual(by_type["triple_riding"]["plate_status"], "Unreadable")

        self.assertEqual(by_type["red_light"]["track_id"], 103)
        self.assertEqual(by_type["red_light"]["plate_number"], "UP63AB1234")
        self.assertEqual(by_type["red_light"]["plate_status"], "Recognized")

        self.assertEqual(by_type["wrong_way"]["track_id"], 104)
        self.assertEqual(by_type["wrong_way"]["plate_number"], "Unreadable")
        self.assertEqual(by_type["wrong_way"]["plate_status"], "Unreadable")

        # Verify SQLite plate_status filters on both violations & number_plates
        rec_viols = database.get_violations(plate_status="Recognized", db_path=self.test_db)
        unr_viols = database.get_violations(plate_status="Unreadable", db_path=self.test_db)
        self.assertEqual(rec_viols["filtered_count"], 2)
        self.assertEqual(unr_viols["filtered_count"], 2)
        plates_rec = database.get_plate_detections(plate_status="Recognized", db_path=self.test_db)
        plates_unr = database.get_plate_detections(plate_status="Unreadable", db_path=self.test_db)
        self.assertEqual(plates_rec["recognized_total"], 2)
        self.assertEqual(plates_unr["unreadable_total"], 2)

        database.clear_plate_detections(db_path=self.test_db, plates_dir=tmp_plates)
        database.clear_violations(db_path=self.test_db, evidence_dir=tmp_evidence)


if __name__ == "__main__":
    unittest.main()

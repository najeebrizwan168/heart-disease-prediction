import datetime
import json
import tempfile

import pandas as pd
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from . import ml
from .choices import DOCTOR_APPROVED, DOCTOR_PENDING
from .models import Admin_Helath_CSV, ContactMessage, Doctor, Feedback, Patient, Search_Data

HIGH_RISK = {"age": 63, "sex": 1, "cp": 0, "trestbps": 150, "chol": 286, "fbs": 1, "restecg": 0,
             "thalach": 108, "exang": 1, "oldpeak": 2.6, "slope": 1, "ca": 3, "thal": 3}
LOW_RISK = {"age": 35, "sex": 0, "cp": 2, "trestbps": 118, "chol": 190, "fbs": 0, "restecg": 1,
            "thalach": 182, "exang": 0, "oldpeak": 0.0, "slope": 2, "ca": 0, "thal": 2}


class MLTests(TestCase):
    def test_label_direction_high_risk_profile_predicts_disease(self):
        p = ml.predict(HIGH_RISK)
        self.assertTrue(p.has_disease)
        self.assertGreater(p.probability, 0.8)

    def test_label_direction_low_risk_profile_predicts_healthy(self):
        p = ml.predict(LOW_RISK)
        self.assertFalse(p.has_disease)
        self.assertLess(p.probability, 0.2)

    def test_model_quality(self):
        m = ml.get_metrics()
        self.assertGreater(m["accuracy"], 0.78)
        self.assertGreater(m["roc_auc"], 0.85)
        self.assertEqual(sum(sum(r) for r in m["confusion_matrix"]), m["n_test"])

    def test_dataset_validation(self):
        with self.assertRaises(ml.DatasetError):
            ml.validate_dataset(pd.DataFrame({"age": [1, 2]}))
        df = ml.load_dataset(ml.settings.REAL_DATASET)
        self.assertEqual(len(df), 303)
        bad = df.copy()
        bad.loc[0, "target"] = 5
        with self.assertRaises(ml.DatasetError):
            ml.validate_dataset(bad)

    def test_risk_factors_and_describe(self):
        self.assertTrue(any("cholesterol" in f.lower() for f in ml.risk_factors(HIGH_RISK)))
        self.assertEqual(ml.risk_factors(LOW_RISK), [])
        self.assertIn(("Sex", "Male"), ml.describe(HIGH_RISK))


class SyntheticDataTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from . import synthetic
        cls.real = ml.load_dataset(ml.settings.REAL_DATASET)
        cls.syn = synthetic.generate(cls.real, n=500, seed=1)
        cls.synthetic = synthetic

    def test_shape_columns_and_labels(self):
        self.assertEqual(len(self.syn), 500)
        self.assertEqual(list(self.syn.columns), ml.REQUIRED_COLUMNS)
        self.assertEqual(set(self.syn["target"]), {0, 1})
        ml.validate_dataset(self.syn)  # must pass the same validation as an uploaded dataset

    def test_values_are_valid_codes_and_in_range(self):
        for col, choices in ml.CHOICES.items():
            self.assertTrue(set(self.syn[col]).issubset({v for v, _ in choices}), col)
        for col in ["age", "trestbps", "chol", "thalach", "oldpeak"]:
            self.assertGreaterEqual(self.syn[col].min(), self.real[col].min())
            self.assertLessEqual(self.syn[col].max(), self.real[col].max())

    def test_label_meaning_preserved_and_no_copies(self):
        healthy, disease = self.syn[self.syn.target == 1], self.syn[self.syn.target == 0]
        self.assertGreater(healthy["thalach"].mean(), disease["thalach"].mean() + 10)
        self.assertGreater(disease["oldpeak"].mean(), healthy["oldpeak"].mean())
        self.assertEqual(self.synthetic.quality_report(self.real, self.syn)["exact_copies_of_real_patients"], 0)

    def test_synthetic_dataset_has_500_patients(self):
        df = ml.load_dataset(ml.settings.SYNTHETIC_DATASET)
        self.assertEqual(len(df), 500)

    def test_model_is_trained_on_the_real_patients(self):
        self.assertEqual(ml.settings.DEFAULT_DATASET, ml.settings.REAL_DATASET)
        m = ml.get_metrics()
        self.assertEqual(m["n_rows"], 302)  # 303 rows, one patient is listed twice
        self.assertEqual(m["model_name"], ml.MODEL_NAME)


_TEST_MEDIA = tempfile.mkdtemp(prefix="hdps_test_media_")


@override_settings(MEDIA_ROOT=_TEST_MEDIA)  # uploads made by tests never touch the real media folder
class BaseWebTest(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.admin = User.objects.create_user("admin", password="adminpass1", is_staff=True, is_superuser=True)
        u = User.objects.create_user("pat", password="patpass1", first_name="Ali", last_name="Raza")
        cls.patient = Patient.objects.create(user=u, contact="0300", address="Lahore", dob=datetime.date(1970, 1, 1))
        u2 = User.objects.create_user("pat2", password="patpass1")
        cls.patient2 = Patient.objects.create(user=u2, contact="0301", address="Karachi", dob=datetime.date(1980, 1, 1))
        d = User.objects.create_user("doc", password="docpass1", first_name="Ayesha")
        cls.doctor = Doctor.objects.create(user=d, contact="0302", address="Lahore", category="Cardiologist", status=DOCTOR_APPROVED)
        d2 = User.objects.create_user("doc2", password="docpass1")
        cls.pending = Doctor.objects.create(user=d2, contact="0303", address="Lahore", status=DOCTOR_PENDING)
        cls.rec = Search_Data.objects.create(patient=cls.patient, result="1", probability=0.9, prediction_accuracy="83.6",
                                             model_name="LR", values_list=json.dumps(HIGH_RISK))
        cls.rec2 = Search_Data.objects.create(patient=cls.patient2, result="0", probability=0.1, values_list=json.dumps(LOW_RISK))
        Feedback.objects.create(user=u, messages="Nice")
        ContactMessage.objects.create(name="X", email="x@example.com", subject="Hi", message="Hello")


class AuthTests(BaseWebTest):
    def test_patient_login_redirects_to_dashboard(self):
        r = self.client.post(reverse("login"), {"uname": "pat", "pwd": "patpass1"}, follow=True)
        self.assertRedirects(r, reverse("patient_home"))

    def test_pending_doctor_cannot_login(self):
        self.client.post(reverse("login"), {"uname": "doc2", "pwd": "docpass1"})
        self.assertNotIn("_auth_user_id", self.client.session)

    def test_approved_doctor_login(self):
        r = self.client.post(reverse("login"), {"uname": "doc", "pwd": "docpass1"}, follow=True)
        self.assertRedirects(r, reverse("doctor_home"))

    def test_admin_login_bad_credentials_does_not_crash(self):
        r = self.client.post(reverse("login_admin"), {"uname": "nobody", "pwd": "x"})
        self.assertEqual(r.status_code, 200)
        r = self.client.post(reverse("login_admin"), {"uname": "pat", "pwd": "patpass1"})
        self.assertNotIn("_auth_user_id", self.client.session)

    def test_register_patient_and_duplicate(self):
        img = SimpleUploadedFile("a.png", b"\x89PNG\r\n", content_type="image/png")
        data = {"first_name": "New", "last_name": "User", "username": "newuser", "email": "n@example.com",
                "password": "s3cretpw!", "confirm_password": "s3cretpw!", "contact": "0300 1234567",
                "dob": "1990-01-01", "address": "Lahore", "role": "Patient", "image": img}
        r = self.client.post(reverse("signup"), data)
        self.assertRedirects(r, reverse("login"))
        self.assertTrue(Patient.objects.filter(user__username="newuser").exists())
        data["username"] = "pat"
        data.pop("image")
        r = self.client.post(reverse("signup"), data)
        self.assertContains(r, "already taken")

    def test_register_doctor_is_pending(self):
        data = {"first_name": "D", "last_name": "R", "username": "newdoc", "email": "d@example.com",
                "password": "s3cretpw!", "confirm_password": "s3cretpw!", "contact": "0300 1234567",
                "dob": "1980-01-01", "address": "Multan", "role": "Doctor", "category": "Cardiologist"}
        self.client.post(reverse("signup"), data)
        self.assertEqual(Doctor.objects.get(user__username="newdoc").status, DOCTOR_PENDING)

    def test_change_password_requires_old_password(self):
        self.client.login(username="pat", password="patpass1")
        r = self.client.post(reverse("change_password"), {"old_password": "wrong", "new_password": "brandnew9!", "confirm_password": "brandnew9!"})
        self.assertContains(r, "incorrect")
        r = self.client.post(reverse("change_password"), {"old_password": "patpass1", "new_password": "brandnew9!", "confirm_password": "brandnew9!"})
        self.assertRedirects(r, reverse("dashboard"), target_status_code=302)
        self.assertTrue(User.objects.get(username="pat").check_password("brandnew9!"))


class PredictionFlowTests(BaseWebTest):
    def test_patient_prediction_end_to_end(self):
        self.client.login(username="pat", password="patpass1")
        r = self.client.post(reverse("add_heartdetail"), HIGH_RISK)
        rec = Search_Data.objects.filter(patient=self.patient).first()
        self.assertRedirects(r, reverse("prediction_result", args=[rec.pk]))
        self.assertEqual(rec.result, "1")
        page = self.client.get(reverse("prediction_result", args=[rec.pk]))
        self.assertContains(page, "Risk of heart disease detected")
        self.assertContains(page, "Dr. Ayesha")  # doctor in the same city is recommended

    def test_invalid_values_rejected(self):
        self.client.login(username="pat", password="patpass1")
        bad = dict(HIGH_RISK, cp=834, chol=83933)
        r = self.client.post(reverse("add_heartdetail"), bad)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(Search_Data.objects.filter(patient=self.patient).count(), 1)

    def test_patient_cannot_see_other_patients_result(self):
        self.client.login(username="pat", password="patpass1")
        self.assertEqual(self.client.get(reverse("prediction_result", args=[self.rec2.pk])).status_code, 404)

    def test_doctor_sees_only_own_city(self):
        self.client.login(username="doc", password="docpass1")
        self.assertEqual(self.client.get(reverse("prediction_result", args=[self.rec.pk])).status_code, 200)
        self.assertEqual(self.client.get(reverse("prediction_result", args=[self.rec2.pk])).status_code, 404)

    def test_delete_requires_post(self):
        self.client.login(username="pat", password="patpass1")
        self.assertEqual(self.client.get(reverse("delete_searched", args=[self.rec.pk])).status_code, 405)
        self.client.post(reverse("delete_searched", args=[self.rec.pk]))
        self.assertFalse(Search_Data.objects.filter(pk=self.rec.pk).exists())

    def test_csv_export(self):
        self.client.force_login(self.admin)
        r = self.client.get(reverse("export_searches"))
        self.assertEqual(r["Content-Type"], "text/csv")
        self.assertIn("Risk of heart disease", r.content.decode())


class AdminTests(BaseWebTest):
    def test_approve_doctor(self):
        self.client.force_login(self.admin)
        self.client.post(reverse("assign_status", args=[self.pending.pk]))
        self.pending.refresh_from_db()
        self.assertEqual(self.pending.status, DOCTOR_APPROVED)

    def test_add_doctor(self):
        self.client.force_login(self.admin)
        r = self.client.post(reverse("add_doctor"), {"first_name": "Z", "last_name": "K", "email": "z@example.com",
                                                     "username": "zk", "password": "zkpass12", "contact": "0300",
                                                     "address": "Quetta", "category": "Cardiologist"})
        self.assertRedirects(r, reverse("view_doctor"))
        self.assertTrue(Doctor.objects.get(user__username="zk").is_approved)

    def test_invalid_dataset_upload_rejected(self):
        self.client.force_login(self.admin)
        f = SimpleUploadedFile("bad.csv", b"a,b\n1,2\n", content_type="text/csv")
        r = self.client.post(reverse("model_performance"), {"name": "bad", "csv_file": f})
        self.assertContains(r, "Missing required column")
        self.assertEqual(Admin_Helath_CSV.objects.count(), 0)

    def test_delete_patient_removes_user(self):
        self.client.force_login(self.admin)
        self.client.post(reverse("delete_patient", args=[self.patient2.pk]))
        self.assertFalse(User.objects.filter(username="pat2").exists())

    def test_api_admin_only(self):
        self.assertIn(self.client.get("/api/v1/patient/").status_code, (401, 403))
        self.client.login(username="pat", password="patpass1")
        self.assertEqual(self.client.get("/api/v1/patient/").status_code, 403)
        self.client.force_login(self.admin)
        self.assertEqual(self.client.get("/api/v1/patient/").status_code, 200)


class CrawlTests(BaseWebTest):
    """Every page renders for the roles allowed and redirects for the others – never a 500."""

    def pages(self):
        return [
            reverse(n) for n in [
                "home", "about", "contact", "gallery", "login", "login_admin", "signup", "dashboard", "change_password",
                "profile_doctor", "edit_profile", "view_search_pat", "patient_home", "add_heartdetail", "sent_feedback",
                "search_doctor", "doctor_home", "view_patient", "export_searches", "admin_home", "view_doctor",
                "add_doctor", "view_feedback", "model_performance",
            ]
        ] + [
            reverse("prediction_result", args=[self.rec.pk]),
            reverse("change_doctor", args=[self.doctor.pk]),
            reverse("predict_desease", args=["1", "88"]),
            "/does-not-exist/",
        ]

    def crawl(self):
        results = {}
        for url in self.pages():
            r = self.client.get(url)
            self.assertLess(r.status_code, 500, f"{url} -> {r.status_code}")
            results[url] = r.status_code
        return results

    def test_anonymous(self):
        res = self.crawl()
        self.assertEqual(res[reverse("home")], 200)
        self.assertEqual(res[reverse("admin_home")], 302)
        self.assertEqual(res[reverse("add_heartdetail")], 302)
        self.assertEqual(res["/does-not-exist/"], 404)

    def test_patient(self):
        self.client.login(username="pat", password="patpass1")
        res = self.crawl()
        self.assertEqual(res[reverse("add_heartdetail")], 200)
        self.assertEqual(res[reverse("admin_home")], 302)
        self.assertEqual(res[reverse("view_doctor")], 302)

    def test_doctor(self):
        self.client.login(username="doc", password="docpass1")
        res = self.crawl()
        self.assertEqual(res[reverse("doctor_home")], 200)
        self.assertEqual(res[reverse("view_patient")], 200)
        self.assertEqual(res[reverse("add_heartdetail")], 302)
        self.assertEqual(res[reverse("model_performance")], 302)

    def test_admin(self):
        self.client.force_login(self.admin)
        res = self.crawl()
        for name in ["admin_home", "view_doctor", "add_doctor", "view_feedback", "model_performance", "view_patient"]:
            self.assertEqual(res[reverse(name)], 200, name)

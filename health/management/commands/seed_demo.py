import datetime
import json

from django.contrib.auth.models import User
from django.core.management.base import BaseCommand
from django.db import transaction

from health import ml
from health.choices import DOCTOR_APPROVED, DOCTOR_PENDING
from health.models import Doctor, Patient, Search_Data

ADMIN = ("admin", "admin123")
DOCTOR = ("doctor", "doctor123")
PATIENT = ("patient", "patient123")

SAMPLE_PROFILES = [
    # a low-risk and a high-risk example so dashboards are not empty
    {"age": 41, "sex": 0, "cp": 1, "trestbps": 126, "chol": 198, "fbs": 0, "restecg": 1, "thalach": 172,
     "exang": 0, "oldpeak": 0.0, "slope": 2, "ca": 0, "thal": 2},
    {"age": 63, "sex": 1, "cp": 0, "trestbps": 150, "chol": 286, "fbs": 1, "restecg": 0, "thalach": 108,
     "exang": 1, "oldpeak": 2.6, "slope": 1, "ca": 2, "thal": 3},
]


class Command(BaseCommand):
    help = "Create demo admin / doctor / patient accounts (safe to run more than once)."

    def add_arguments(self, parser):
        parser.add_argument("--no-samples", action="store_true", help="Do not create sample predictions.")

    @transaction.atomic
    def handle(self, *args, **opts):
        admin, created = User.objects.get_or_create(username=ADMIN[0], defaults={"first_name": "System", "last_name": "Admin"})
        if created:
            admin.is_staff = admin.is_superuser = True
            admin.set_password(ADMIN[1])
            admin.save()

        def make(username, password, first, last, email):
            u, c = User.objects.get_or_create(username=username, defaults={"first_name": first, "last_name": last, "email": email})
            if c:
                u.set_password(password)
                u.save()
            return u

        du = make(DOCTOR[0], DOCTOR[1], "Ayesha", "Khan", "doctor@example.com")
        Doctor.objects.get_or_create(user=du, defaults=dict(
            contact="0300-0000000", address="Lahore", category="Cardiologist", status=DOCTOR_APPROVED,
            dob=datetime.date(1985, 3, 14)))
        du2 = make("doctor2", "doctor123", "Bilal", "Ahmed", "doctor2@example.com")
        Doctor.objects.get_or_create(user=du2, defaults=dict(
            contact="0301-0000000", address="Karachi", category="General Physician", status=DOCTOR_PENDING,
            dob=datetime.date(1988, 7, 2)))

        pu = make(PATIENT[0], PATIENT[1], "Ali", "Raza", "patient@example.com")
        patient, _ = Patient.objects.get_or_create(user=pu, defaults=dict(
            contact="0333-0000000", address="Lahore", dob=datetime.date(1970, 5, 20)))

        if not opts["no_samples"] and not Search_Data.objects.filter(patient=patient).exists():
            for values in SAMPLE_PROFILES:
                p = ml.predict(values)
                Search_Data.objects.create(
                    patient=patient, prediction_accuracy=f"{p.accuracy * 100:.2f}",
                    result="1" if p.has_disease else "0", probability=p.probability,
                    model_name=p.model_name, values_list=json.dumps(values))

        self.stdout.write(self.style.SUCCESS("Demo data ready. Login credentials:"))
        self.stdout.write(f"  Admin   : {ADMIN[0]} / {ADMIN[1]}   (Login > Admin)")
        self.stdout.write(f"  Doctor  : {DOCTOR[0]} / {DOCTOR[1]}  (approved, city Lahore)")
        self.stdout.write("  Doctor2 : doctor2 / doctor123 (pending approval)")
        self.stdout.write(f"  Patient : {PATIENT[0]} / {PATIENT[1]} (city Lahore)")

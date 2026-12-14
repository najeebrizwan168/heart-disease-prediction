import json

from django.contrib.auth.models import User
from django.db import models

from .choices import DOCTOR_STATUS, DOCTOR_APPROVED


class Patient(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True)
    contact = models.CharField(max_length=100, null=True)
    address = models.CharField(max_length=100, null=True)
    dob = models.DateField(null=True)
    image = models.FileField(null=True, blank=True)

    def __str__(self):
        return self.user.username if self.user else f"Patient #{self.pk}"

    @property
    def full_name(self):
        return self.user.get_full_name() or self.user.username


class Doctor(models.Model):
    status = models.IntegerField(choices=DOCTOR_STATUS, null=True, default=2)
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True)
    contact = models.CharField(max_length=100, null=True)
    address = models.CharField(max_length=100, null=True)
    category = models.CharField(max_length=100, null=True, blank=True)
    doj = models.DateField(null=True, blank=True)
    dob = models.DateField(null=True, blank=True)
    image = models.FileField(null=True, blank=True)

    def __str__(self):
        return self.user.username if self.user else f"Doctor #{self.pk}"

    @property
    def is_approved(self):
        return self.status == DOCTOR_APPROVED

    @property
    def full_name(self):
        return self.user.get_full_name() or self.user.username


class Admin_Helath_CSV(models.Model):
    """A training dataset uploaded by the admin. The newest valid one is used for training."""

    name = models.CharField(max_length=100, null=True)
    csv_file = models.FileField(null=True, blank=True, upload_to="datasets/")
    uploaded = models.DateTimeField(auto_now_add=True, null=True)
    rows = models.PositiveIntegerField(null=True, blank=True)

    def __str__(self):
        return self.name or f"Dataset #{self.pk}"


class Search_Data(models.Model):
    """One prediction made for a patient."""

    patient = models.ForeignKey(Patient, on_delete=models.CASCADE, null=True)
    prediction_accuracy = models.CharField(max_length=100, null=True, blank=True)
    # "1" = risk of heart disease, "0" = healthy
    result = models.CharField(max_length=100, null=True, blank=True)
    probability = models.FloatField(null=True, blank=True)
    model_name = models.CharField(max_length=100, null=True, blank=True)
    values_list = models.TextField(null=True, blank=True)
    created = models.DateTimeField(auto_now_add=True, null=True)

    class Meta:
        ordering = ["-id"]

    def __str__(self):
        return f"{self.patient} – {self.created:%Y-%m-%d %H:%M}" if self.created else str(self.patient)

    @property
    def has_disease(self):
        return str(self.result) == "1"

    @property
    def values(self):
        try:
            data = json.loads(self.values_list or "{}")
            return data if isinstance(data, dict) else {}
        except (ValueError, TypeError):
            return {}

    @property
    def risk_percent(self):
        if self.probability is None:
            return None
        return round(self.probability * 100, 1)


class Feedback(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True)
    messages = models.TextField(null=True)
    date = models.DateField(auto_now=True)

    class Meta:
        ordering = ["-id"]

    def __str__(self):
        return self.user.username if self.user else f"Feedback #{self.pk}"


class ContactMessage(models.Model):
    name = models.CharField(max_length=100)
    email = models.EmailField()
    subject = models.CharField(max_length=150)
    message = models.TextField()
    created = models.DateTimeField(auto_now_add=True)
    is_read = models.BooleanField(default=False)

    class Meta:
        ordering = ["-id"]

    def __str__(self):
        return f"{self.name}: {self.subject}"

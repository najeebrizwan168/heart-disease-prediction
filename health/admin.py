from django.contrib import admin

from .models import Admin_Helath_CSV, ContactMessage, Doctor, Feedback, Patient, Search_Data


@admin.register(Patient)
class PatientAdmin(admin.ModelAdmin):
    list_display = ("user", "contact", "address", "dob")
    search_fields = ("user__username", "user__first_name", "user__last_name", "address")


@admin.register(Doctor)
class DoctorAdmin(admin.ModelAdmin):
    list_display = ("user", "category", "address", "contact", "status")
    list_filter = ("status",)
    search_fields = ("user__username", "user__first_name", "user__last_name", "address", "category")


@admin.register(Search_Data)
class SearchDataAdmin(admin.ModelAdmin):
    list_display = ("patient", "result", "probability", "model_name", "created")
    list_filter = ("result",)


@admin.register(Admin_Helath_CSV)
class DatasetAdmin(admin.ModelAdmin):
    list_display = ("name", "rows", "uploaded")


@admin.register(Feedback)
class FeedbackAdmin(admin.ModelAdmin):
    list_display = ("user", "date")


@admin.register(ContactMessage)
class ContactMessageAdmin(admin.ModelAdmin):
    list_display = ("name", "email", "subject", "created", "is_read")

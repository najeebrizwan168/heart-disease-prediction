import csv
import json

from django.contrib import messages
from django.contrib.auth import authenticate, login, logout, update_session_auth_hash
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.db import transaction
from django.db.models import Count, Q
from django.http import HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.http import require_POST

from . import ml
from .choices import DOCTOR_APPROVED, DOCTOR_PENDING
from .forms import (
    ChangePasswordForm,
    ContactForm,
    DatasetUploadForm,
    DoctorForm,
    DoctorSearchForm,
    FeedbackForm,
    HeartDataForm,
    ProfileForm,
    RegisterForm,
)
from .models import Admin_Helath_CSV, ContactMessage, Doctor, Feedback, Patient, Search_Data
from .roles import (
    ADMIN,
    DOCTOR,
    PATIENT,
    admin_required,
    get_doctor,
    get_patient,
    get_role,
    patient_required,
    role_required,
)


# =========================================================================== helpers
def _safe_next(request, default):
    nxt = request.POST.get("next") or request.GET.get("next")
    if nxt and url_has_allowed_host_and_scheme(nxt, allowed_hosts={request.get_host()}):
        return nxt
    return default


def _searches_visible_to(user):
    """Prediction records a user may see: own (patient), same city (doctor) or all (admin)."""
    role = get_role(user)
    qs = Search_Data.objects.select_related("patient__user")
    if role == ADMIN:
        return qs
    if role == DOCTOR:
        doc = get_doctor(user)
        return qs.filter(patient__address__iexact=(doc.address or "").strip())
    if role == PATIENT:
        return qs.filter(patient=get_patient(user))
    return qs.none()


def _model_metrics_or_none():
    try:
        return ml.get_metrics()
    except Exception:  # noqa: BLE001 – dashboard must still render if the model fails
        return None


# =========================================================================== public pages
def Home(request):
    stats = {
        "patients": Patient.objects.count(),
        "doctors": Doctor.objects.filter(status=DOCTOR_APPROVED).count(),
        "predictions": Search_Data.objects.count(),
    }
    return render(request, "home.html", {"stats": stats, "metrics": _model_metrics_or_none()})


def About(request):
    return render(request, "about.html", {"metrics": _model_metrics_or_none()})


def Contact(request):
    form = ContactForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        ContactMessage.objects.create(**form.cleaned_data)
        messages.success(request, "Thank you! Your message has been sent. We will get back to you soon.")
        return redirect("contact")
    return render(request, "contact.html", {"form": form})


def Gallery(request):
    return redirect("about")


# =========================================================================== authentication
def Login_User(request):
    if request.user.is_authenticated:
        return redirect("dashboard")
    if request.method == "POST":
        u = request.POST.get("uname", "").strip()
        p = request.POST.get("pwd", "")
        user = authenticate(request, username=u, password=p)
        if user is None:
            messages.error(request, "Username and password do not match.")
        else:
            role = get_role(user)
            doctor = get_doctor(user)
            if role is None and doctor is not None and doctor.status != DOCTOR_APPROVED:
                messages.warning(
                    request,
                    "Your doctor account is waiting for admin approval. Please try again later.",
                )
            elif role is None:
                messages.error(request, "This account has no patient or doctor profile.")
            else:
                login(request, user)
                messages.success(request, f"Welcome back, {user.first_name or user.username}!")
                return redirect(_safe_next(request, "dashboard"))
    return render(request, "login.html", {"admin_login": False})


def Login_admin(request):
    if request.user.is_authenticated and request.user.is_staff:
        return redirect("admin_home")
    if request.method == "POST":
        u = request.POST.get("uname", "").strip()
        p = request.POST.get("pwd", "")
        user = authenticate(request, username=u, password=p)
        if user is not None and user.is_staff:
            login(request, user)
            messages.success(request, "Logged in as administrator.")
            return redirect(_safe_next(request, "admin_home"))
        messages.error(request, "Invalid administrator credentials.")
    return render(request, "login.html", {"admin_login": True})


def Signup_User(request):
    if request.user.is_authenticated:
        return redirect("dashboard")
    form = RegisterForm(request.POST or None, request.FILES or None)
    if request.method == "POST" and form.is_valid():
        d = form.cleaned_data
        with transaction.atomic():
            user = User.objects.create_user(
                username=d["username"], email=d["email"], password=d["password"],
                first_name=d["first_name"], last_name=d["last_name"],
            )
            common = dict(user=user, contact=d["contact"], address=d["address"].strip(), dob=d["dob"], image=d["image"])
            if d["role"] == "Patient":
                Patient.objects.create(**common)
                messages.success(request, "Registration successful! You can now log in.")
            else:
                Doctor.objects.create(category=d["category"] or "General Physician", status=DOCTOR_PENDING, **common)
                messages.success(
                    request, "Registration successful! Your doctor account will be active after admin approval."
                )
        return redirect("login")
    return render(request, "register.html", {"form": form})


def Logout(request):
    logout(request)
    messages.info(request, "You have been logged out.")
    return redirect("home")


@login_required
def dashboard(request):
    role = get_role(request.user)
    if role == ADMIN:
        return redirect("admin_home")
    if role == DOCTOR:
        return redirect("doctor_home")
    if role == PATIENT:
        return redirect("patient_home")
    logout(request)
    messages.error(request, "Your account has no profile. Please contact the administrator.")
    return redirect("login")


@login_required
def Change_Password(request):
    form = ChangePasswordForm(request.user, request.POST or None)
    if request.method == "POST" and form.is_valid():
        request.user.set_password(form.cleaned_data["new_password"])
        request.user.save()
        update_session_auth_hash(request, request.user)
        messages.success(request, "Your password has been changed.")
        return redirect("dashboard")
    return render(request, "change_password.html", {"form": form})


# =========================================================================== profile
@role_required(PATIENT, DOCTOR)
def View_My_Detail(request):
    profile = get_patient(request.user) or get_doctor(request.user)
    return render(request, "profile.html", {"pro": profile, "is_doctor": get_role(request.user) == DOCTOR})


@role_required(PATIENT, DOCTOR)
def Edit_My_deatail(request):
    is_doctor = get_role(request.user) == DOCTOR
    profile = get_doctor(request.user) if is_doctor else get_patient(request.user)
    u = request.user
    initial = {
        "first_name": u.first_name, "last_name": u.last_name, "email": u.email,
        "contact": profile.contact, "address": profile.address, "category": getattr(profile, "category", ""),
    }
    form = ProfileForm(request.POST or None, request.FILES or None, initial=initial, is_doctor=is_doctor)
    if request.method == "POST" and form.is_valid():
        d = form.cleaned_data
        u.first_name, u.last_name, u.email = d["first_name"], d["last_name"], d["email"]
        u.save()
        profile.contact, profile.address = d["contact"], d["address"].strip()
        if is_doctor:
            profile.category = d.get("category")
        if d.get("image"):
            profile.image = d["image"]
        profile.save()
        messages.success(request, "Your details have been updated.")
        return redirect("profile_doctor")
    return render(request, "edit_profile.html", {"form": form, "pro": profile})


# =========================================================================== patient
@patient_required
def User_Home(request):
    patient = get_patient(request.user)
    history = Search_Data.objects.filter(patient=patient)
    latest = history.first()
    ctx = {
        "patient": patient,
        "latest": latest,
        "recent": history[:5],
        "total": history.count(),
        "risky": history.filter(result="1").count(),
        "doctors": Doctor.objects.filter(status=DOCTOR_APPROVED).count(),
    }
    return render(request, "patient_home.html", ctx)


@patient_required
def add_heartdetail(request):
    form = HeartDataForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        values = form.as_values()
        try:
            pred = ml.predict(values)
        except Exception as exc:  # noqa: BLE001
            messages.error(request, f"The prediction model is not available right now ({exc}).")
            return render(request, "add_heartdetail.html", {"form": form})
        record = Search_Data.objects.create(
            patient=get_patient(request.user),
            prediction_accuracy=f"{pred.accuracy * 100:.2f}",
            result="1" if pred.has_disease else "0",
            probability=pred.probability,
            model_name=pred.model_name,
            values_list=json.dumps(values),
        )
        return redirect("prediction_result", pk=record.pk)
    return render(request, "add_heartdetail.html", {"form": form, "choices": ml.CHOICES})


@role_required(PATIENT, DOCTOR, ADMIN)
def prediction_result(request, pk):
    record = get_object_or_404(_searches_visible_to(request.user), pk=pk)
    values = record.values
    doctors = Doctor.objects.none()
    if record.has_disease:
        approved = Doctor.objects.filter(status=DOCTOR_APPROVED).select_related("user")
        city = (record.patient.address or "").strip() if record.patient else ""
        doctors = approved.filter(address__iexact=city)
        nearby = doctors.exists()
        if not nearby:
            doctors = approved[:6]
    else:
        nearby = False
    ctx = {
        "record": record,
        "details": ml.describe(values) if values else [],
        "factors": ml.risk_factors(values) if values else [],
        "doctors": doctors,
        "nearby": nearby,
        "risk_level": ml.Prediction(record.has_disease, record.probability or 0, 0, "").risk_level
        if record.probability is not None else None,
    }
    return render(request, "predict_disease.html", ctx)


def predict_desease(request, pred, accuracy):
    """Legacy URL from the old version: send users to their newest result instead."""
    return redirect("view_search_pat")


@patient_required
def sent_feedback(request):
    form = FeedbackForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        Feedback.objects.create(user=request.user, messages=form.cleaned_data["message"])
        messages.success(request, "Thank you! Your feedback has been sent to the administrator.")
        return redirect("sent_feedback")
    mine = Feedback.objects.filter(user=request.user)[:5]
    return render(request, "sent_feedback.html", {"form": form, "mine": mine})


@role_required(PATIENT, ADMIN)
def search_doctor(request):
    form = DoctorSearchForm(request.GET or None)
    doctors = Doctor.objects.filter(status=DOCTOR_APPROVED).select_related("user")
    if form.is_valid():
        q = form.cleaned_data.get("q")
        city = form.cleaned_data.get("city")
        cat = form.cleaned_data.get("category")
        if q:
            doctors = doctors.filter(
                Q(user__first_name__icontains=q) | Q(user__last_name__icontains=q) | Q(user__username__icontains=q)
            )
        if city:
            doctors = doctors.filter(address__icontains=city)
        if cat:
            doctors = doctors.filter(category__icontains=cat)
    return render(request, "search_doctor.html", {"form": form, "doctors": doctors})


# =========================================================================== doctor
@role_required(DOCTOR)
def Doctor_Home(request):
    doc = get_doctor(request.user)
    searches = _searches_visible_to(request.user)
    patients = Patient.objects.filter(address__iexact=(doc.address or "").strip())
    ctx = {
        "doc": doc,
        "patients": patients.count(),
        "total": searches.count(),
        "risky": searches.filter(result="1").count(),
        "recent": searches[:8],
    }
    return render(request, "doctor_home.html", ctx)


# =========================================================================== shared lists
@role_required(PATIENT, DOCTOR, ADMIN)
def view_search_pat(request):
    data = _searches_visible_to(request.user)
    return render(request, "view_search_pat.html", {"data": data, "role": get_role(request.user)})


@role_required(PATIENT, ADMIN)
@require_POST
def delete_searched(request, pid):
    record = get_object_or_404(_searches_visible_to(request.user), id=pid)
    record.delete()
    messages.success(request, "Prediction record deleted.")
    return redirect("view_search_pat")


@role_required(DOCTOR, ADMIN)
def View_Patient(request):
    patients = Patient.objects.select_related("user").annotate(n_pred=Count("search_data"))
    if get_role(request.user) == DOCTOR:
        doc = get_doctor(request.user)
        patients = patients.filter(address__iexact=(doc.address or "").strip())
    return render(request, "view_patient.html", {"patient": patients, "role": get_role(request.user)})


# =========================================================================== admin
@admin_required
def Admin_Home(request):
    searches = Search_Data.objects.select_related("patient__user")
    ctx = {
        "dis": searches.count(),
        "risky": searches.filter(result="1").count(),
        "pat": Patient.objects.count(),
        "doc": Doctor.objects.count(),
        "pending": Doctor.objects.exclude(status=DOCTOR_APPROVED).count(),
        "feed": Feedback.objects.count(),
        "contacts": ContactMessage.objects.filter(is_read=False).count(),
        "recent": searches[:6],
        "metrics": _model_metrics_or_none(),
    }
    return render(request, "admin_home.html", ctx)


@admin_required
def View_Doctor(request):
    doc = Doctor.objects.select_related("user").order_by("status", "-id")
    return render(request, "view_doctor.html", {"doc": doc})


@admin_required
def add_doctor(request, pid=None):
    doctor = get_object_or_404(Doctor, id=pid) if pid else None
    form = DoctorForm(request.POST or None, request.FILES or None, instance=doctor)
    if request.method == "POST" and form.is_valid():
        d = form.cleaned_data
        with transaction.atomic():
            doc = form.save(commit=False)
            if doctor is None:
                doc.user = User.objects.create_user(username=d["username"], password=d["password"])
                doc.status = DOCTOR_APPROVED
            u = doc.user
            u.first_name, u.last_name, u.email = d["first_name"], d["last_name"], d["email"]
            u.save()
            doc.address = (doc.address or "").strip()
            doc.save()
        messages.success(request, "Doctor saved successfully.")
        return redirect("view_doctor")
    return render(request, "add_doctor.html", {"form": form, "doctor": doctor})


@admin_required
@require_POST
def assign_status(request, pid):
    doctor = get_object_or_404(Doctor, id=pid)
    if doctor.status == DOCTOR_APPROVED:
        doctor.status = DOCTOR_PENDING
        messages.success(request, f"Approval withdrawn for Dr. {doctor.full_name}.")
    else:
        doctor.status = DOCTOR_APPROVED
        messages.success(request, f"Dr. {doctor.full_name} has been approved.")
    doctor.save()
    return redirect("view_doctor")


@admin_required
@require_POST
def delete_doctor(request, pid):
    doctor = get_object_or_404(Doctor, id=pid)
    if doctor.user:
        doctor.user.delete()  # cascades to the Doctor row
    else:
        doctor.delete()
    messages.success(request, "Doctor deleted.")
    return redirect("view_doctor")


@admin_required
@require_POST
def delete_patient(request, pid):
    patient = get_object_or_404(Patient, id=pid)
    if patient.user:
        patient.user.delete()
    else:
        patient.delete()
    messages.success(request, "Patient deleted.")
    return redirect("view_patient")


@admin_required
def View_Feedback(request):
    return render(
        request,
        "view_feedback.html",
        {"dis": Feedback.objects.select_related("user"), "contacts": ContactMessage.objects.all()},
    )


@admin_required
@require_POST
def delete_feedback(request, pid):
    get_object_or_404(Feedback, id=pid).delete()
    messages.success(request, "Feedback deleted.")
    return redirect("view_feedback")


@admin_required
@require_POST
def contact_message_action(request, pid):
    msg = get_object_or_404(ContactMessage, id=pid)
    if request.POST.get("action") == "delete":
        msg.delete()
        messages.success(request, "Message deleted.")
    else:
        msg.is_read = True
        msg.save()
    return redirect("view_feedback")


@admin_required
def model_performance(request):
    form = DatasetUploadForm(request.POST or None, request.FILES or None)
    if request.method == "POST":
        if request.POST.get("action") == "retrain":
            try:
                ml.train(dataset_path=ml.active_dataset_path())
                messages.success(request, "The model has been re-trained successfully.")
            except Exception as exc:  # noqa: BLE001
                messages.error(request, f"Training failed: {exc}")
            return redirect("model_performance")
        if form.is_valid():
            ds = Admin_Helath_CSV.objects.create(
                name=form.cleaned_data["name"], csv_file=form.cleaned_data["csv_file"], rows=form.rows
            )
            try:
                ml.train(dataset_path=ds.csv_file.path)
                messages.success(request, f"Dataset '{ds.name}' uploaded ({ds.rows} rows) and the model re-trained.")
            except Exception as exc:  # noqa: BLE001
                ds.delete()
                messages.error(request, f"Training on the new dataset failed, the previous model is kept: {exc}")
            return redirect("model_performance")
    metrics = _model_metrics_or_none()
    try:
        summary = ml.feature_summary()
    except Exception:  # noqa: BLE001
        summary = []
    syn = (metrics or {}).get("synthetic_report")
    real_check = syn["real_check_per_model"].get(metrics["model_name"]) if syn and "real_check_per_model" in syn else None
    ctx = {
        "form": form,
        "metrics": metrics,
        "syn": syn,
        "real_check": real_check,
        "summary": summary,
        "datasets": Admin_Helath_CSV.objects.order_by("-id"),
        "target_one_means_healthy": ml.TARGET_ONE_MEANS_HEALTHY,
    }
    return render(request, "model_performance.html", ctx)


@admin_required
@require_POST
def delete_dataset(request, pid):
    ds = get_object_or_404(Admin_Helath_CSV, id=pid)
    ds.csv_file.delete(save=False)
    ds.delete()
    try:
        ml.train(dataset_path=ml.active_dataset_path())
        messages.success(request, "Dataset removed and the model re-trained on the active dataset.")
    except Exception as exc:  # noqa: BLE001
        messages.error(request, f"Dataset removed, but re-training failed: {exc}")
    return redirect("model_performance")


@role_required(DOCTOR, ADMIN)
def export_searches_csv(request):
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="prediction_logs.csv"'
    writer = csv.writer(response)
    writer.writerow(["id", "date", "patient", "city", "result", "risk_probability", "model", "model_accuracy"] + ml.FEATURES)
    for r in _searches_visible_to(request.user):
        v = r.values
        writer.writerow(
            [
                r.id,
                r.created.strftime("%Y-%m-%d %H:%M") if r.created else "",
                r.patient.full_name if r.patient else "",
                r.patient.address if r.patient else "",
                "Risk of heart disease" if r.has_disease else "Healthy",
                f"{r.probability:.3f}" if r.probability is not None else "",
                r.model_name or "",
                r.prediction_accuracy or "",
            ]
            + [v.get(f, "") for f in ml.FEATURES]
        )
    return response


# =========================================================================== errors
def page_not_found(request, exception):
    return render(request, "error.html", {"code": 404, "title": "Page not found"}, status=404)


def server_error(request):
    return render(request, "error.html", {"code": 500, "title": "Something went wrong"}, status=500)

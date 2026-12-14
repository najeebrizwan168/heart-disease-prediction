"""Role detection and access-control decorators (admin / doctor / patient)."""

from functools import wraps

from django.contrib import messages
from django.shortcuts import redirect

ADMIN = "admin"
DOCTOR = "doctor"
PATIENT = "patient"


def get_patient(user):
    if not user.is_authenticated:
        return None
    return user.patient_set.first()


def get_doctor(user):
    if not user.is_authenticated:
        return None
    return user.doctor_set.first()


def get_role(user):
    if not user.is_authenticated:
        return None
    if user.is_staff:
        return ADMIN
    if get_patient(user):
        return PATIENT
    doctor = get_doctor(user)
    if doctor and doctor.is_approved:  # unapproved doctors get no access until the admin approves them
        return DOCTOR
    return None


def role_required(*roles):
    """Allow the view only for logged-in users whose role is in ``roles``."""

    def decorator(view):
        @wraps(view)
        def wrapper(request, *args, **kwargs):
            if not request.user.is_authenticated:
                messages.info(request, "Please log in to continue.")
                login_url = "login_admin" if roles == (ADMIN,) else "login"
                return redirect(f"{_url(login_url)}?next={request.path}")
            if get_role(request.user) not in roles:
                messages.error(request, "You do not have permission to open that page.")
                return redirect("dashboard")
            return view(request, *args, **kwargs)

        return wrapper

    return decorator


def _url(name):
    from django.urls import reverse

    return reverse(name)


admin_required = role_required(ADMIN)
patient_required = role_required(PATIENT)
doctor_required = role_required(DOCTOR)

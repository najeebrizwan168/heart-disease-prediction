from django.conf import settings

from .roles import get_role

SITE_NAME = "AI Heart Disease Prediction System"
SITE_SHORT_NAME = "CardioPredict AI"
PROJECT_TYPE = "Artificial Intelligence Project"
DEVELOPERS = ["Najeeb ul Rehman", "Abdul Moez", "Usman"]
SUPERVISOR = "Sir Asif"


def site_info(request):
    role = get_role(request.user) if hasattr(request, "user") else None
    return {
        "SITE_NAME": SITE_NAME,
        "SITE_SHORT_NAME": SITE_SHORT_NAME,
        "PROJECT_TYPE": PROJECT_TYPE,
        "DEVELOPERS": DEVELOPERS,
        "SUPERVISOR": SUPERVISOR,
        "user_role": role,
        "SHOW_DEMO": settings.DEBUG,
    }

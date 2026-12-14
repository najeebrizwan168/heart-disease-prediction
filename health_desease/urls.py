"""URL configuration – Heart Disease Prediction System."""

from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import include, path

from health import views as v

from .apirep import routerep

admin.site.site_header = "Heart Disease Prediction – Administration"
admin.site.site_title = "Heart Disease Prediction"
admin.site.index_title = "Database administration"

urlpatterns = [
    path("api/v1/", include(routerep.urls)),
    path("admin/", admin.site.urls),

    # public
    path("", v.Home, name="home"),
    path("about", v.About, name="about"),
    path("contact", v.Contact, name="contact"),
    path("gallery", v.Gallery, name="gallery"),
    path("login", v.Login_User, name="login"),
    path("login_admin", v.Login_admin, name="login_admin"),
    path("signup", v.Signup_User, name="signup"),
    path("logout", v.Logout, name="logout"),

    # every logged-in user
    path("dashboard", v.dashboard, name="dashboard"),
    path("change_password", v.Change_Password, name="change_password"),
    path("profile_doctor", v.View_My_Detail, name="profile_doctor"),
    path("edit_profile", v.Edit_My_deatail, name="edit_profile"),
    path("view_search_pat", v.view_search_pat, name="view_search_pat"),
    path("result/<int:pk>/", v.prediction_result, name="prediction_result"),

    # patient
    path("patient_home", v.User_Home, name="patient_home"),
    path("add_heartdetail", v.add_heartdetail, name="add_heartdetail"),
    path("sent_feedback", v.sent_feedback, name="sent_feedback"),
    path("search_doctor", v.search_doctor, name="search_doctor"),
    path("delete_searched/<int:pid>", v.delete_searched, name="delete_searched"),
    path("predict_desease/<str:pred>/<str:accuracy>/", v.predict_desease, name="predict_desease"),

    # doctor
    path("doctor_home", v.Doctor_Home, name="doctor_home"),
    path("view_patient", v.View_Patient, name="view_patient"),
    path("export_searches", v.export_searches_csv, name="export_searches"),

    # admin
    path("admin_home", v.Admin_Home, name="admin_home"),
    path("view_doctor", v.View_Doctor, name="view_doctor"),
    path("add_doctor", v.add_doctor, name="add_doctor"),
    path("change_doctor/<int:pid>/", v.add_doctor, name="change_doctor"),
    path("assign_status/<int:pid>", v.assign_status, name="assign_status"),
    path("delete_doctor/<int:pid>", v.delete_doctor, name="delete_doctor"),
    path("delete_patient/<int:pid>", v.delete_patient, name="delete_patient"),
    path("view_feedback", v.View_Feedback, name="view_feedback"),
    path("delete_feedback/<int:pid>", v.delete_feedback, name="delete_feedback"),
    path("contact_message/<int:pid>", v.contact_message_action, name="contact_message_action"),
    path("model", v.model_performance, name="model_performance"),
    path("delete_dataset/<int:pid>", v.delete_dataset, name="delete_dataset"),
] + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

handler404 = "health.views.page_not_found"
handler500 = "health.views.server_error"

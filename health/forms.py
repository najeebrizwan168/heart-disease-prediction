import datetime

from django import forms
from django.contrib.auth.models import User
from django.contrib.auth.password_validation import validate_password

from . import ml
from .models import Doctor

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".jfif")


def _validate_image(f):
    if f and not str(f.name).lower().endswith(IMAGE_TYPES):
        raise forms.ValidationError("Please upload an image file (jpg, png, gif or webp).")
    if f and f.size > 3 * 1024 * 1024:
        raise forms.ValidationError("Image must be smaller than 3 MB.")
    return f


class StyledFormMixin:
    """Adds the CSS class used by the new UI to every widget."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for field in self.fields.values():
            w = field.widget
            if isinstance(w, forms.RadioSelect):
                continue
            css = "form-select" if isinstance(w, forms.Select) else "form-input"
            w.attrs["class"] = (w.attrs.get("class", "") + " " + css).strip()


# --------------------------------------------------------------------------- accounts
class RegisterForm(StyledFormMixin, forms.Form):
    ROLE_CHOICES = (("Patient", "Patient"), ("Doctor", "Doctor"))

    first_name = forms.CharField(max_length=50)
    last_name = forms.CharField(max_length=50)
    username = forms.RegexField(
        regex=r"^[\w.@+-]+$", max_length=50,
        error_messages={"invalid": "Use only letters, numbers and @/./+/-/_ characters."},
    )
    email = forms.EmailField()
    password = forms.CharField(widget=forms.PasswordInput, min_length=6)
    confirm_password = forms.CharField(widget=forms.PasswordInput)
    contact = forms.RegexField(regex=r"^[0-9+\-\s]{7,20}$", error_messages={"invalid": "Enter a valid phone number."})
    dob = forms.DateField(label="Date of birth", widget=forms.DateInput(attrs={"type": "date"}))
    address = forms.CharField(label="City", max_length=100)
    category = forms.CharField(label="Specialization (doctors only)", max_length=100, required=False)
    image = forms.FileField(label="Profile photo (optional)", required=False, validators=[_validate_image])
    role = forms.ChoiceField(choices=ROLE_CHOICES, widget=forms.RadioSelect, initial="Patient")

    def clean_username(self):
        u = self.cleaned_data["username"]
        if User.objects.filter(username__iexact=u).exists():
            raise forms.ValidationError("This username is already taken.")
        return u

    def clean_dob(self):
        d = self.cleaned_data["dob"]
        if d >= datetime.date.today():
            raise forms.ValidationError("Date of birth must be in the past.")
        return d

    def clean(self):
        data = super().clean()
        p, c = data.get("password"), data.get("confirm_password")
        if p and c and p != c:
            self.add_error("confirm_password", "Passwords do not match.")
        if p:
            try:
                validate_password(p)
            except forms.ValidationError as e:
                self.add_error("password", e)
        return data


class ChangePasswordForm(StyledFormMixin, forms.Form):
    old_password = forms.CharField(widget=forms.PasswordInput)
    new_password = forms.CharField(widget=forms.PasswordInput, min_length=6)
    confirm_password = forms.CharField(widget=forms.PasswordInput)

    def __init__(self, user, *args, **kwargs):
        self.user = user
        super().__init__(*args, **kwargs)

    def clean_old_password(self):
        p = self.cleaned_data["old_password"]
        if not self.user.check_password(p):
            raise forms.ValidationError("Your current password is incorrect.")
        return p

    def clean(self):
        data = super().clean()
        n, c = data.get("new_password"), data.get("confirm_password")
        if n and c and n != c:
            self.add_error("confirm_password", "New password and confirmation do not match.")
        if n:
            try:
                validate_password(n, self.user)
            except forms.ValidationError as e:
                self.add_error("new_password", e)
        return data


class ProfileForm(StyledFormMixin, forms.Form):
    first_name = forms.CharField(max_length=50)
    last_name = forms.CharField(max_length=50)
    email = forms.EmailField()
    contact = forms.RegexField(regex=r"^[0-9+\-\s]{7,20}$", error_messages={"invalid": "Enter a valid phone number."})
    address = forms.CharField(label="City", max_length=100)
    category = forms.CharField(label="Specialization", max_length=100, required=False)
    image = forms.FileField(label="Change photo", required=False, validators=[_validate_image])

    def __init__(self, *args, is_doctor=False, **kwargs):
        super().__init__(*args, **kwargs)
        if not is_doctor:
            del self.fields["category"]


class DoctorForm(StyledFormMixin, forms.ModelForm):
    """Used by the admin to add or edit a doctor."""

    first_name = forms.CharField(max_length=50)
    last_name = forms.CharField(max_length=50)
    email = forms.EmailField()
    username = forms.RegexField(regex=r"^[\w.@+-]+$", max_length=50, required=False)
    password = forms.CharField(widget=forms.PasswordInput, required=False, min_length=6)

    class Meta:
        model = Doctor
        fields = ["contact", "address", "category", "dob", "image"]
        labels = {"address": "City", "category": "Specialization", "dob": "Date of birth"}
        widgets = {"dob": forms.DateInput(attrs={"type": "date"})}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["contact"].required = True
        self.fields["address"].required = True
        self.fields["image"].validators.append(_validate_image)
        if self.instance and self.instance.pk and self.instance.user:
            u = self.instance.user
            self.fields["first_name"].initial = u.first_name
            self.fields["last_name"].initial = u.last_name
            self.fields["email"].initial = u.email
            del self.fields["username"]
            del self.fields["password"]
        else:
            self.fields["username"].required = True
            self.fields["password"].required = True

    def clean_username(self):
        u = self.cleaned_data.get("username")
        if u and User.objects.filter(username__iexact=u).exists():
            raise forms.ValidationError("This username is already taken.")
        return u


# --------------------------------------------------------------------------- prediction
def _choice(name):
    return forms.TypedChoiceField(
        label=ml.LABELS[name], coerce=int, choices=[(v, t) for v, t in ml.CHOICES[name]]
    )


class HeartDataForm(StyledFormMixin, forms.Form):
    """The 13 clinical parameters, with medically plausible ranges."""

    age = forms.IntegerField(label=ml.LABELS["age"], min_value=1, max_value=120, help_text="years")
    sex = _choice("sex")
    cp = _choice("cp")
    trestbps = forms.IntegerField(label=ml.LABELS["trestbps"], min_value=60, max_value=250, help_text="mm Hg (normal ≈ 120)")
    chol = forms.IntegerField(label=ml.LABELS["chol"], min_value=80, max_value=700, help_text="mg/dl (desirable < 200)")
    fbs = _choice("fbs")
    restecg = _choice("restecg")
    thalach = forms.IntegerField(label=ml.LABELS["thalach"], min_value=50, max_value=230, help_text="beats per minute")
    exang = _choice("exang")
    oldpeak = forms.DecimalField(
        label=ml.LABELS["oldpeak"], min_value=0, max_value=10, max_digits=3, decimal_places=1,
        help_text="mm, from the exercise ECG (0 – 6.2 typical)",
    )
    slope = _choice("slope")
    ca = _choice("ca")
    thal = _choice("thal")

    def as_values(self):
        d = dict(self.cleaned_data)
        d["oldpeak"] = float(d["oldpeak"])
        return {f: d[f] for f in ml.FEATURES}


class DatasetUploadForm(StyledFormMixin, forms.Form):
    name = forms.CharField(max_length=100, initial="Heart dataset")
    csv_file = forms.FileField(label="CSV file")

    def clean_csv_file(self):
        f = self.cleaned_data["csv_file"]
        if not f.name.lower().endswith(".csv"):
            raise forms.ValidationError("Please upload a .csv file.")
        try:
            df = ml.load_dataset(f)
        except ml.DatasetError as e:
            raise forms.ValidationError(str(e)) from e
        finally:
            f.seek(0)
        self.rows = len(df)
        return f


class FeedbackForm(StyledFormMixin, forms.Form):
    message = forms.CharField(widget=forms.Textarea(attrs={"rows": 6}), max_length=2000)


class ContactForm(StyledFormMixin, forms.Form):
    name = forms.CharField(max_length=100)
    email = forms.EmailField()
    subject = forms.CharField(max_length=150)
    message = forms.CharField(widget=forms.Textarea(attrs={"rows": 5}), max_length=3000)


class DoctorSearchForm(StyledFormMixin, forms.Form):
    q = forms.CharField(label="Name", required=False)
    city = forms.CharField(required=False)
    category = forms.CharField(label="Specialization", required=False)

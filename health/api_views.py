from rest_framework import permissions, viewsets

from . import models, serializers


class PatientViewset(viewsets.ReadOnlyModelViewSet):
    """Read-only patient list for administrators (session authentication)."""

    queryset = models.Patient.objects.select_related("user").all()
    serializer_class = serializers.PatientSerializer
    permission_classes = [permissions.IsAdminUser]

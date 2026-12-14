from rest_framework import serializers

from . import models


class PatientSerializer(serializers.ModelSerializer):
    username = serializers.CharField(source="user.username", read_only=True)
    first_name = serializers.CharField(source="user.first_name", read_only=True)
    last_name = serializers.CharField(source="user.last_name", read_only=True)
    predictions = serializers.SerializerMethodField()

    class Meta:
        model = models.Patient
        fields = ("id", "username", "first_name", "last_name", "address", "contact", "predictions")

    def get_predictions(self, obj):
        return obj.search_data_set.count()

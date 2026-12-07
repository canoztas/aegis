"""Order model for the storefront."""
from django.db import models


class Order(models.Model):
    customer_name = models.CharField(max_length=120)
    region = models.CharField(max_length=40)
    status = models.CharField(max_length=20, default="open")
    total = models.DecimalField(max_digits=10, decimal_places=2)
    created_at = models.DateTimeField(auto_now_add=True)

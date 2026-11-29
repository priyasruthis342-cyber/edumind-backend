const mongoose = require('mongoose');

const dayPassSchema = new mongoose.Schema(
  {
    mobile: {
      type: String,
      required: true,
      trim: true,
      index: true
    },
    paidDate: {
      type: String,
      required: true
    },
    expiresAt: {
      type: Number,
      required: true
    },
    paymentId: {
      type: String,
      required: true
    },
    createdAt: {
      type: Date,
      default: Date.now,
      expires: 86400 * 2 // Automatically delete passes older than 48 hours
    }
  },
  {
    timestamps: true
  }
);

// Compound index for fast queries: mobile + paidDate
dayPassSchema.index({ mobile: 1, paidDate: 1 });

module.exports = mongoose.models.DayPass || mongoose.model('DayPass', dayPassSchema);

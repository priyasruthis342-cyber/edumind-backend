const express = require('express');
const router = express.Router();
const Razorpay = require('razorpay');
const crypto = require('crypto');
const DayPass = require('./DayPass');

// Live Razorpay API credentials
const key_id = process.env.RAZORPAY_KEY_ID || 'rzp_live_U0SAD2W1CHDQG0';
const key_secret = process.env.RAZORPAY_KEY_SECRET || 'zbLVt5TrT2RQ6zDjf1MS9xlD';

const razorpay = new Razorpay({
  key_id,
  key_secret,
});

/**
 * Calculates the exact timestamp of next 12:00 AM (Midnight)
 * Enforces strict 12 AM to 12 AM daily validity window.
 */
function getNextMidnightTimestamp() {
  const now = new Date();
  const nextMidnight = new Date(now.getFullYear(), now.getMonth(), now.getDate() + 1, 0, 0, 0, 0);
  return nextMidnight.getTime();
}

function getTodayDateString() {
  const now = new Date();
  return `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(now.getDate()).padStart(2, '0')}`;
}

/**
 * GET /api/payment/config
 * Returns live public key ID & pricing info
 */
router.get('/config', (req, res) => {
  return res.json({
    success: true,
    key_id,
    currency: 'INR',
    amount: 100, // 100 paise = ₹1.00
    displayAmount: '₹1.00',
    mode: 'live',
    expiresAt: getNextMidnightTimestamp(),
    todayDate: getTodayDateString()
  });
});

/**
 * POST /api/payment/create-order
 * Creates an official Live Razorpay order for ₹1.00 ( 100 paise)
 */
router.post('/create-order', async (req, res) => {
  try {
    const { receipt, notes = {} } = req.body;

    const options = {
      amount: 100, // Strictly ₹1.00 (100 paise)
      currency: 'INR',
      receipt: receipt || `rcpt_${Date.now().toString(36)}`,
      payment_capture: 1, // Auto-capture payment
      notes: {
        app: 'EduMind AI',
        plan: 'Daily Pass (12 AM to 12 AM)',
        ...notes
      }
    };

    const order = await razorpay.orders.create(options);
    console.log(`💳 Live Razorpay Order Created: ${order.id} for amount ₹${order.amount / 100}`);

    return res.status(200).json({
      success: true,
      order_id: order.id,
      amount: order.amount,
      currency: order.currency,
      key_id,
      mode: 'live'
    });
  } catch (error) {
    console.error('Razorpay Create Order Error:', error);
    return res.status(500).json({
      success: false,
      message: 'Failed to create Razorpay live order.',
      error: error.message
    });
  }
});

// Verified payment cache by phone number (clears daily at midnight)
// Key: 10-digit clean mobile number, Value: { paidDate, expiresAt, paymentId }
const verifiedPhonesToday = new Map();

/**
 * POST /api/payment/verify
 * Verifies live Razorpay payment signature & returns midnight expiration
 */
router.post('/verify', (req, res) => {
  try {
    const { razorpay_order_id, razorpay_payment_id, razorpay_signature, mobile } = req.body;

    if (!razorpay_order_id || !razorpay_payment_id || !razorpay_signature) {
      return res.status(400).json({
        success: false,
        message: 'Order ID, Payment ID, and Signature are required.'
      });
    }

    const generatedSignature = crypto
      .createHmac('sha256', key_secret)
      .update(`${razorpay_order_id}|${razorpay_payment_id}`)
      .digest('hex');

    if (generatedSignature === razorpay_signature) {
      const expiresAt = getNextMidnightTimestamp();
      const paidDate = getTodayDateString();

      if (mobile) {
        const cleanMobile = String(mobile).replace(/\D/g, '').slice(-10);
        if (cleanMobile.length === 10) {
          verifiedPhonesToday.set(cleanMobile, {
            paidDate,
            expiresAt,
            paymentId: razorpay_payment_id
          });
          // Also persist in MongoDB Atlas to survive server sleeping / cold starts
          DayPass.findOneAndUpdate(
            { mobile: cleanMobile, paidDate },
            { mobile: cleanMobile, paidDate, expiresAt, paymentId: razorpay_payment_id },
            { upsert: true, new: true }
          ).catch((e) => console.warn('DayPass MongoDB sync notice:', e.message));
          console.log(`📱 Phone ${cleanMobile} recorded as paid for today until midnight.`);
        }
      }

      console.log(`✅ Live Razorpay Payment Verified: ${razorpay_payment_id} (Expires at midnight: ${new Date(expiresAt).toLocaleString()})`);
      return res.status(200).json({
        success: true,
        verified: true,
        payment_id: razorpay_payment_id,
        order_id: razorpay_order_id,
        paidDate,
        expiresAt,
        message: 'Payment verified successfully! Access granted until 12:00 AM Midnight.'
      });
    } else {
      console.warn(`❌ Razorpay Signature Mismatch for payment ${razorpay_payment_id}`);
      return res.status(400).json({
        success: false,
        verified: false,
        message: 'Invalid payment signature.'
      });
    }
  } catch (error) {
    console.error('Razorpay Verify Error:', error);
    return res.status(500).json({
      success: false,
      message: 'Payment verification failed.',
      error: error.message
    });
  }
});

/**
 * POST /api/payment/check-phone
 * Checks if a 10-digit mobile number has already paid ₹1 for today
 */
router.post('/check-phone', async (req, res) => {
  try {
    const { mobile } = req.body || {};
    if (!mobile) return res.json({ success: true, paid: false });

    const cleanMobile = String(mobile).replace(/\D/g, '').slice(-10);
    const now = Date.now();
    const today = getTodayDateString();

    // 1. In-memory fast check
    const record = verifiedPhonesToday.get(cleanMobile);
    if (record && record.paidDate === today && now < record.expiresAt) {
      return res.json({
        success: true,
        paid: true,
        mobile: cleanMobile,
        paidDate: record.paidDate,
        expiresAt: record.expiresAt,
        paymentId: record.paymentId,
        message: 'Active pass found for this phone number.'
      });
    }

    // 2. MongoDB Atlas persistent check
    try {
      const dbPass = await DayPass.findOne({ mobile: cleanMobile, paidDate: today, expiresAt: { $gt: now } });
      if (dbPass) {
        verifiedPhonesToday.set(cleanMobile, {
          paidDate: dbPass.paidDate,
          expiresAt: dbPass.expiresAt,
          paymentId: dbPass.paymentId
        });
        return res.json({
          success: true,
          paid: true,
          mobile: cleanMobile,
          paidDate: dbPass.paidDate,
          expiresAt: dbPass.expiresAt,
          paymentId: dbPass.paymentId,
          message: 'Active pass restored from MongoDB Atlas.'
        });
      }
    } catch (dbErr) {
      console.warn('DayPass MongoDB lookup notice:', dbErr.message);
    }

    return res.json({ success: true, paid: false });
  } catch (err) {
    return res.status(500).json({ success: false, paid: false, error: err.message });
  }
});

/**
 * GET /api/payment/check-phone?mobile=9876543210
 */
router.get('/check-phone', async (req, res) => {
  try {
    const { mobile } = req.query || {};
    if (!mobile) return res.json({ success: true, paid: false });
    const cleanMobile = String(mobile).replace(/\D/g, '').slice(-10);
    const now = Date.now();
    const today = getTodayDateString();

    const record = verifiedPhonesToday.get(cleanMobile);
    if (record && record.paidDate === today && now < record.expiresAt) {
      return res.json({
        success: true,
        paid: true,
        mobile: cleanMobile,
        paidDate: record.paidDate,
        expiresAt: record.expiresAt,
        paymentId: record.paymentId
      });
    }

    try {
      const dbPass = await DayPass.findOne({ mobile: cleanMobile, paidDate: today, expiresAt: { $gt: now } });
      if (dbPass) {
        verifiedPhonesToday.set(cleanMobile, {
          paidDate: dbPass.paidDate,
          expiresAt: dbPass.expiresAt,
          paymentId: dbPass.paymentId
        });
        return res.json({
          success: true,
          paid: true,
          mobile: cleanMobile,
          paidDate: dbPass.paidDate,
          expiresAt: dbPass.expiresAt,
          paymentId: dbPass.paymentId
        });
      }
    } catch (dbErr) {
      console.warn('DayPass MongoDB lookup notice:', dbErr.message);
    }

    return res.json({ success: true, paid: false });
  } catch (err) {
    return res.status(500).json({ success: false, paid: false, error: err.message });
  }
});
      paid: true,
      mobile: cleanMobile,
      paidDate: record.paidDate,
      expiresAt: record.expiresAt,
      paymentId: record.paymentId
    });
  }
  return res.json({ success: true, paid: false });
});

module.exports = router;

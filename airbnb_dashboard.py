import math
import pickle

import pandas as pd
import streamlit as st


# --------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="Airbnb Host Price Recommender",
    page_icon="🏠",
    layout="wide"
)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    with open("airbnb_price_model.pkl", "rb") as file:
        price_model = pickle.load(file)

    with open("price_columns.pkl", "rb") as file:
        price_columns = pickle.load(file)

    return price_model, price_columns


try:
    price_model, price_columns = load_model()

except FileNotFoundError:

    st.error(
        "Model files are missing. Keep airbnb_price_model.pkl "
        "and price_columns.pkl in the same folder as app.py."
    )

    st.stop()


# --------------------------------------------------
# LOCATIONS FROM DATASET
# --------------------------------------------------

locations = {
    "New York City": (40.7128, -74.0060),
    "Los Angeles": (34.0522, -118.2437),
    "San Francisco": (37.7749, -122.4194),
    "Chicago": (41.8781, -87.6298),
    "Boston": (42.3601, -71.0589),
    "Washington DC": (38.9072, -77.0369)
}


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🏠 Airbnb Host Price Recommender")

st.write(
    "Enter your property details to get a recommended nightly price "
    "for your Airbnb listing."
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("About This Project")

    st.write(
        """
        This machine-learning application helps Airbnb hosts estimate
        a suitable starting price for their property.
        """
    )

    st.subheader("Model inputs")

    st.write(
        """
        - Property location
        - Room type
        - Number of guests
        - Bedrooms
        - Bathrooms
        - Number of reviews
        - Host experience
        - Number of amenities
        """
    )

    st.info(
        "The model predicts log price internally and converts it "
        "back into US dollars."
    )

    st.warning(
        "The predicted price is only an estimate. Actual pricing may "
        "vary depending on season, local demand and nearby competition."
    )


# --------------------------------------------------
# PROPERTY DETAILS
# --------------------------------------------------

st.header("📍 Property Details")

column1, column2, column3 = st.columns(3)


with column1:

    selected_location = st.selectbox(
        "Property location",
        list(locations.keys())
    )

    room_type = st.selectbox(
        "Room type",
        [
            "Entire home/apt",
            "Private room",
            "Shared room"
        ]
    )

    accommodates = st.slider(
        "Maximum number of guests",
        min_value=1,
        max_value=16,
        value=2
    )


with column2:

    bedrooms = st.slider(
        "Number of bedrooms",
        min_value=0,
        max_value=10,
        value=1
    )

    bathrooms = st.slider(
        "Number of bathrooms",
        min_value=0.0,
        max_value=8.0,
        value=1.0,
        step=0.5
    )

    number_of_reviews = st.number_input(
        "Current number of reviews",
        min_value=0,
        max_value=1000,
        value=0
    )


with column3:

    host_tenure = st.slider(
        "Host experience in years",
        min_value=0.0,
        max_value=20.0,
        value=0.0,
        step=0.5
    )

    amenity_count = st.slider(
        "Number of amenities",
        min_value=0,
        max_value=50,
        value=10
    )

    instant_booking = st.checkbox(
        "I plan to enable instant booking"
    )


# --------------------------------------------------
# PREDICTION BUTTON
# --------------------------------------------------

st.divider()

predict_button = st.button(
    "💵 Get Recommended Price",
    type="primary",
    use_container_width=True
)


# --------------------------------------------------
# MAKE PREDICTION
# --------------------------------------------------

if predict_button:

    latitude, longitude = locations[selected_location]

    input_data = pd.DataFrame(
        {
            "accommodates": [accommodates],
            "bathrooms": [bathrooms],
            "bedrooms": [bedrooms],
            "latitude": [latitude],
            "longitude": [longitude],
            "number_of_reviews": [number_of_reviews],
            "host_tenure": [host_tenure],
            "amenity_count": [amenity_count],
            "room_type": [room_type]
        }
    )


    # Convert room type to dummy columns
    input_data = pd.get_dummies(
        input_data,
        columns=["room_type"],
        drop_first=True
    )


    # Match the model's training columns
    input_data = input_data.reindex(
        columns=price_columns,
        fill_value=0
    )


    # Predict log price
    predicted_log_price = price_model.predict(input_data)[0]


    # Convert log price to dollars
    predicted_price = math.exp(predicted_log_price)


    # Suggested range
    lower_price = predicted_price * 0.90
    upper_price = predicted_price * 1.10


    # --------------------------------------------------
    # PRICE RESULTS
    # --------------------------------------------------

    st.success("Price recommendation generated successfully.")

    st.header("💰 Pricing Recommendation")

    price_column1, price_column2, price_column3 = st.columns(3)


    with price_column1:

        st.metric(
            label="Recommended nightly price",
            value=f"${predicted_price:,.2f}"
        )


    with price_column2:

        st.metric(
            label="Lower starting price",
            value=f"${lower_price:,.2f}"
        )


    with price_column3:

        st.metric(
            label="High-demand price",
            value=f"${upper_price:,.2f}"
        )


    st.info(
        f"""
        A suitable starting price for this property is approximately
        **${predicted_price:,.2f} per night**.

        The host may keep the price between
        **${lower_price:,.2f} and ${upper_price:,.2f}**
        depending on local demand.
        """
    )


    # --------------------------------------------------
    # PROPERTY SUMMARY
    # --------------------------------------------------

    st.header("🏡 Property Summary")

    summary_column1, summary_column2, summary_column3 = st.columns(3)


    with summary_column1:

        st.write("**Location**")
        st.write(selected_location)

        st.write("**Room type**")
        st.write(room_type)


    with summary_column2:

        st.write("**Guest capacity**")
        st.write(accommodates)

        st.write("**Bedrooms**")
        st.write(bedrooms)


    with summary_column3:

        st.write("**Bathrooms**")
        st.write(bathrooms)

        st.write("**Amenities**")
        st.write(amenity_count)


    # --------------------------------------------------
    # INSTANT BOOKING
    # --------------------------------------------------

    st.header("⚡ Booking Setting")

    if instant_booking:

        st.success(
            "Instant booking is enabled. Guests will be able to book "
            "the property without waiting for manual host approval."
        )

    else:

        st.info(
            "Instant booking is disabled. The host can review each "
            "booking request before accepting it."
        )


    # --------------------------------------------------
    # REVENUE ESTIMATION
    # --------------------------------------------------

    st.divider()

    st.header("📈 Revenue Estimation")

    booked_nights = st.slider(
        "Expected booked nights per month",
        min_value=1,
        max_value=30,
        value=15
    )

    monthly_revenue = predicted_price * booked_nights
    yearly_revenue = monthly_revenue * 12
    occupancy_rate = booked_nights / 30 * 100


    revenue_column1, revenue_column2, revenue_column3 = st.columns(3)


    with revenue_column1:

        st.metric(
            label="Expected occupancy",
            value=f"{occupancy_rate:.1f}%"
        )


    with revenue_column2:

        st.metric(
            label="Estimated monthly revenue",
            value=f"${monthly_revenue:,.2f}"
        )


    with revenue_column3:

        st.metric(
            label="Estimated yearly revenue",
            value=f"${yearly_revenue:,.2f}"
        )


    st.caption(
        "Revenue is calculated before Airbnb service fees, taxes, "
        "cleaning charges, maintenance and other operating expenses."
    )


    # --------------------------------------------------
    # HOST RECOMMENDATIONS
    # --------------------------------------------------

    st.header("💡 Recommendations for the Host")

    st.write(
        f"""
        **Normal pricing:** Keep the price near
        **${predicted_price:,.2f} per night**.

        **For a new listing:** Start near
        **${lower_price:,.2f} per night** to attract early bookings.

        **For weekends or high-demand dates:** Increase the price up to
        approximately **${upper_price:,.2f} per night**.

        **After receiving positive reviews:** The host may gradually
        increase the nightly price.
        """
    )
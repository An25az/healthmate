package com.alikhan.healthmate

import android.content.Intent
import android.os.Bundle
import android.widget.ImageView
import androidx.appcompat.app.AppCompatActivity

class MainActivity19 : AppCompatActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main19)

        // Find the ImageView by its ID
        val findSomethingToEatImage1 = findViewById<ImageView>(R.id.findsomethingtoeatimage1)
        val findSomethingToEatImage2 = findViewById<ImageView>(R.id.findsomethingtoeatimage2)
        val findSomethingToEatImage3 = findViewById<ImageView>(R.id.findsomethingtoeatimage3)

        val profilelogo = findViewById<ImageView>(R.id.profilelogo)
        val homelogo = findViewById<ImageView>(R.id.homelogo)
        val activitylogo = findViewById<ImageView>(R.id.activitylogo)
        val cameralogo = findViewById<ImageView>(R.id.cameralogo)
        val backarrow = findViewById<ImageView>(R.id.backarrow)
        val dailymealschedule = findViewById<ImageView>(R.id.dailymealschedule)

        // Set an onClickListener to navigate to MainActivity18
        findSomethingToEatImage1.setOnClickListener {
            val intent = Intent(this, MainActivity18::class.java)
            startActivity(intent)
        }

        // Set an onClickListener to navigate to MainActivity24
        findSomethingToEatImage2.setOnClickListener {
            val intent = Intent(this, MainActivity24::class.java)
            startActivity(intent)
        }

        // Set an onClickListener to navigate to MainActivity25
        findSomethingToEatImage3.setOnClickListener {
            val intent = Intent(this, MainActivity25::class.java)
            startActivity(intent)
        }

        // Set an onClickListener to navigate to MainActivity23
        profilelogo.setOnClickListener {
            // Create an intent to start MainActivity23
            val intent = Intent(this, MainActivity23::class.java)
            startActivity(intent)
        }

        // Set an onClickListener to navigate to MainActivity14
        homelogo.setOnClickListener {
            // Create an intent to start MainActivity14
            val intent = Intent(this, MainActivity14::class.java)
            startActivity(intent)
        }

        // Set an onClickListener to navigate to MainActivity17
        activitylogo.setOnClickListener {
            // Create an intent to start MainActivity17
            val intent = Intent(this, MainActivity17::class.java)
            startActivity(intent)
        }

        // Set an onClickListener to navigate to MainActivity26
        cameralogo.setOnClickListener {
            // Create an intent to start MainActivity26
            val intent = Intent(this, MainActivity26::class.java)
            startActivity(intent)
        }

        // Set an onClickListener to navigate to MainActivity17
        backarrow.setOnClickListener {
            // Create an intent to start MainActivity17
            val intent = Intent(this, MainActivity17::class.java)
            startActivity(intent)
        }

        // Set an onClickListener to navigate to MainActivity20
        dailymealschedule.setOnClickListener {
            // Create an intent to start MainActivity20
            val intent = Intent(this, MainActivity20::class.java)
            startActivity(intent)
        }

    }
}

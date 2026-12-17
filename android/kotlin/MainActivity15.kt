package com.alikhan.healthmate

import android.content.Intent
import android.os.Bundle
import android.widget.ImageView
import androidx.appcompat.app.AppCompatActivity
import com.alikhan.healthmate.MainActivity23


class MainActivity15 : AppCompatActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main15)

        val notificationlogo = findViewById<ImageView>(R.id.notificationlogo)
        val profilelogo = findViewById<ImageView>(R.id.profilelogo)
        val homelogo = findViewById<ImageView>(R.id.homelogo)
        val activitylogo = findViewById<ImageView>(R.id.activitylogo)
        val cameralogo = findViewById<ImageView>(R.id.cameralogo)


        // Set an onClickListener to navigate to MainActivity16
        notificationlogo.setOnClickListener {
            // Create an intent to start MainActivity16
            val intent = Intent(this, MainActivity16::class.java)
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


    }
}